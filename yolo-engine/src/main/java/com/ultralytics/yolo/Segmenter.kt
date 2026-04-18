// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.content.Context
import android.graphics.*
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.support.common.ops.CastOp
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ImageProcessor
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.image.ops.ResizeOp
import org.tensorflow.lite.support.image.ops.Rot90Op
import org.tensorflow.lite.support.metadata.MetadataExtractor
import org.yaml.snakeyaml.Yaml
import kotlinx.coroutines.sync.withLock
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import kotlin.math.max
import kotlin.math.min

class Segmenter(
    context: Context,
    modelPath: String,
    override var labels: List<String>,
    private val useGpu: Boolean = true,
    private var numItemsThreshold: Int = 30,
    private val customOptions: Interpreter.Options? = null
) : BasePredictor() {

    private val boxFeatureLength = 4  // (x, y, w, h)
    private val maskConfidenceLength = 32
    private var numClasses = 0
    private var out0NumFeatures = 0
    private var out0NumAnchors = 0
    private var maskH = 0
    private var maskW = 0
    private var maskC = 0

    private lateinit var imageProcessorCameraPortrait: ImageProcessor
    private lateinit var imageProcessorCameraPortraitFront: ImageProcessor
    private lateinit var imageProcessorCameraLandscape: ImageProcessor
    private lateinit var imageProcessorSingleImage: ImageProcessor

    private lateinit var inputBuffer: ByteBuffer
    private lateinit var output0: Array<Array<FloatArray>>
    private lateinit var output1: Array<Array<Array<FloatArray>>>

    init {
        val modelBuffer = YOLOUtils.loadModelFile(context, modelPath)
        val loadedLabels = YOLOFileUtils.loadLabelsFromAppendedZip(context, modelPath)

        if (loadedLabels != null) {
            this.labels = loadedLabels
        } else if (loadLabelsFromFlatbuffers(modelBuffer)) {
            // Labels loaded
        }

        val options = (customOptions ?: Interpreter.Options()).apply {
            if (customOptions == null) {
                setNumThreads(Runtime.getRuntime().availableProcessors())
            }
        }

        if (useGpu) {
            try {
                val delegate = GpuDelegate()
                options.addDelegate(delegate)
                delegates.add(delegate)
            } catch (e: Exception) {
                Log.e("Segmenter", "GPU delegate creation failed", e)
            }
        }

        try {
            interpreter = Interpreter(modelBuffer, options)
        } catch (e: Exception) {
            Log.e("Segmenter", "Failed to initialize interpreter with GPU, falling back to CPU", e)
            delegates.forEach { 
                try { (it as? AutoCloseable)?.close() } catch (ce: Exception) { }
            }
            delegates.clear()
            
            val cpuOptions = Interpreter.Options().apply {
                setNumThreads(Runtime.getRuntime().availableProcessors())
            }
            interpreter = Interpreter(modelBuffer, cpuOptions)
        }
        interpreter.allocateTensors()

        val inputShape = interpreter.getInputTensor(0).shape()
        val inHeight = inputShape[1]
        val inWidth = inputShape[2]
        inputSize = Size(inWidth, inHeight)
        modelInputSize = Pair(inWidth, inHeight)

        val out0Shape = interpreter.getOutputTensor(0).shape()
        val out1Shape = interpreter.getOutputTensor(1).shape()

        out0NumFeatures = out0Shape[1]
        out0NumAnchors = out0Shape[2]
        output0 = Array(out0Shape[0]) { Array(out0NumFeatures) { FloatArray(out0NumAnchors) } }

        maskH = out1Shape[1]
        maskW = out1Shape[2]
        maskC = out1Shape[3]
        output1 = Array(out1Shape[0]) { Array(maskH) { Array(maskW) { FloatArray(maskC) } } }

        inputBuffer = ByteBuffer.allocateDirect(1 * inHeight * inWidth * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }

        imageProcessorCameraPortrait = ImageProcessor.Builder()
            .add(Rot90Op(3))
            .add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()

        imageProcessorCameraPortraitFront = ImageProcessor.Builder()
            .add(Rot90Op(1))
            .add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()

        imageProcessorCameraLandscape = ImageProcessor.Builder()
            .add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()

        imageProcessorSingleImage = ImageProcessor.Builder()
            .add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()
    }

    override fun setNumItemsThreshold(n: Int) {
        numItemsThreshold = n
    }

    override suspend fun predict(bitmap: Bitmap, origWidth: Int, origHeight: Int, rotateForCamera: Boolean, isLandscape: Boolean): YOLOResult = mutex.withLock {
        t0 = System.nanoTime()
        val tensorImage = TensorImage(DataType.FLOAT32)
        tensorImage.load(bitmap)

        val processedImage = if (rotateForCamera) {
            if (isLandscape) imageProcessorCameraLandscape.process(tensorImage)
            else if (isFrontCamera) imageProcessorCameraPortraitFront.process(tensorImage)
            else imageProcessorCameraPortrait.process(tensorImage)
        } else {
            imageProcessorSingleImage.process(tensorImage)
        }

        inputBuffer.clear()
        inputBuffer.put(processedImage.buffer)
        inputBuffer.rewind()

        numClasses = out0NumFeatures - boxFeatureLength - maskConfidenceLength
        val outputMap = mapOf(0 to output0, 1 to output1)
        try {
            interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputMap)
        } catch (e: Exception) {
            Log.e("Segmenter", "Inference error: ${e.message}")
            return@withLock YOLOResult(origShape = Size(origWidth, origHeight), speed = t2, names = labels)
        }
        
        updateTiming()

        val rawDetections = postProcessSegment(output0[0], out0NumAnchors, CONFIDENCE_THRESHOLD, IOU_THRESHOLD)
        val limitedDetections = rawDetections.take(numItemsThreshold)

        val boxes = limitedDetections.map { det ->
            val rectF = RectF(det.box.left * origWidth, det.box.top * origHeight, det.box.right * origWidth, det.box.bottom * origHeight)
            Box(det.cls, labels.getOrElse(det.cls) { "Unknown" }, det.score, rectF, det.box)
        }

        val (combinedMask, probMasks) = generateCombinedMaskImage(limitedDetections, output1[0], maskW, maskH, 0.5f)
        
        YOLOResult(
            origShape = Size(origWidth, origHeight),
            boxes = boxes,
            masks = Masks(probMasks ?: emptyList(), combinedMask),
            speed = t2,
            fps = if (t4 > 0f) (1f / t4).toDouble() else 0.0,
            names = labels
        )
    }

    private fun postProcessSegment(feature: Array<FloatArray>, numAnchors: Int, confidenceThreshold: Float, iouThreshold: Float): List<Detection> {
        val results = mutableListOf<Detection>()
        for (j in 0 until numAnchors) {
            var maxScore = 0f
            var maxClassIdx = 0
            for (c in 0 until numClasses) {
                val score = feature[4 + c][j]
                if (score > maxScore) {
                    maxScore = score
                    maxClassIdx = c
                }
            }

            if (maxScore >= confidenceThreshold) {
                val maskCoeffs = FloatArray(maskConfidenceLength)
                for (m in 0 until maskConfidenceLength) {
                    maskCoeffs[m] = feature[4 + numClasses + m][j]
                }
                val cx = feature[0][j]
                val cy = feature[1][j]
                val w = feature[2][j]
                val h = feature[3][j]
                results.add(Detection(RectF(cx - w / 2f, cy - h / 2f, cx + w / 2f, cy + h / 2f), maxClassIdx, maxScore, maskCoeffs))
            }
        }
        
        val finalDetections = mutableListOf<Detection>()
        for (classIndex in 0 until numClasses) {
            val sameClass = results.filter { it.cls == classIndex }.sortedByDescending { it.score }
            val picked = mutableListOf<Detection>()
            val used = BooleanArray(sameClass.size)
            for (i in sameClass.indices) {
                if (used[i]) continue
                val a = sameClass[i]
                picked.add(a)
                for (j in i + 1 until sameClass.size) {
                    if (used[j]) continue
                    if (iou(a.box, sameClass[j].box) > iouThreshold) used[j] = true
                }
            }
            finalDetections.addAll(picked)
        }
        return finalDetections
    }

    private fun iou(a: RectF, b: RectF): Float {
        val interLeft = max(a.left, b.left)
        val interTop = max(a.top, b.top)
        val interRight = min(a.right, b.right)
        val interBottom = min(a.bottom, b.bottom)
        val interW = max(0f, interRight - interLeft)
        val interH = max(0f, interBottom - interTop)
        val interArea = interW * interH
        val unionArea = a.width() * a.height() + b.width() * b.height() - interArea
        return if (unionArea <= 0f) 0f else interArea / unionArea
    }

    private fun generateCombinedMaskImage(detections: List<Detection>, protos: Array<Array<FloatArray>>, maskW: Int, maskH: Int, threshold: Float): Pair<Bitmap?, List<List<List<Float>>>?> {
        if (detections.isEmpty()) return Pair(null, null)
        val combinedPixels = IntArray(maskW * maskH) { Color.TRANSPARENT }
        val probabilityMasks = mutableListOf<List<List<Float>>>()
        detections.forEach { det ->
            val color = ultralyticsColors[det.cls % ultralyticsColors.size]
            val pm = Array(maskH) { FloatArray(maskW) }
            for (y in 0 until maskH) {
                for (x in 0 until maskW) {
                    var v = 0f
                    for (c in 0 until maskConfidenceLength) v += det.maskCoeffs[c] * protos[y][x][c]
                    pm[y][x] = v
                    if (v > threshold) combinedPixels[y * maskW + x] = color
                }
            }
            probabilityMasks.add(pm.map { it.toList() })
        }
        val bmp = Bitmap.createBitmap(maskW, maskH, Bitmap.Config.ARGB_8888)
        bmp.setPixels(combinedPixels, 0, maskW, 0, 0, maskW, maskH)
        return Pair(bmp, probabilityMasks)
    }

    data class Detection(val box: RectF, val cls: Int, val score: Float, val maskCoeffs: FloatArray)

    private fun loadLabelsFromFlatbuffers(buf: MappedByteBuffer): Boolean = try {
        val extractor = MetadataExtractor(buf)
        extractor.associatedFileNames?.forEach { fileName ->
            extractor.getAssociatedFile(fileName)?.use { stream ->
                val data = Yaml().load<Map<String, Any>>(String(stream.readBytes()))
                (data["names"] as? Map<Int, String>)?.let { labels = it.values.toList(); return true }
            }
        }
        false
    } catch (e: Exception) { false }
}
