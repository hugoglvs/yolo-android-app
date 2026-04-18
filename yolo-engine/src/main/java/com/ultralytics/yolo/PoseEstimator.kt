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

class PoseEstimator(
    context: Context,
    modelPath: String,
    override var labels: List<String>,
    private val useGpu: Boolean = true,
    private var confidenceThreshold: Float = 0.25f,
    private var iouThreshold: Float = 0.7f,
    private var numItemsThreshold: Int = 30,
    private val customOptions: Interpreter.Options? = null
) : BasePredictor() {

    private enum class OutputLayout { FEATURES_FIRST, ANCHORS_FIRST }

    companion object {
        private const val OUTPUT_FEATURES = 56
        private const val KEYPOINTS_COUNT = 17
    }

    private lateinit var imageProcessorCameraPortrait: ImageProcessor
    private lateinit var imageProcessorCameraPortraitFront: ImageProcessor
    private lateinit var imageProcessorCameraLandscape: ImageProcessor
    private lateinit var imageProcessorSingleImage: ImageProcessor

    private lateinit var inputBuffer: ByteBuffer
    private lateinit var outputArray: Array<Array<FloatArray>>
    private var batchSize = 0
    private var numAnchors = 0
    private lateinit var outputLayout: OutputLayout

    init {
        val modelBuffer = YOLOUtils.loadModelFile(context, modelPath)
        val loadedLabels = YOLOFileUtils.loadLabelsFromAppendedZip(context, modelPath)
        if (loadedLabels != null) this.labels = loadedLabels else loadLabelsFromFlatbuffers(modelBuffer)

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
                Log.e("PoseEstimator", "GPU delegate creation failed", e)
            }
        }

        try {
            interpreter = Interpreter(modelBuffer, options)
        } catch (e: Exception) {
            Log.e("PoseEstimator", "Failed to initialize interpreter with GPU, falling back to CPU", e)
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
        
        val outputShape = interpreter.getOutputTensor(0).shape()
        batchSize = outputShape[0]
        outputLayout = if (outputShape[1] == OUTPUT_FEATURES) OutputLayout.FEATURES_FIRST else OutputLayout.ANCHORS_FIRST

        if (outputLayout == OutputLayout.FEATURES_FIRST) {
            numAnchors = outputShape[2]
            outputArray = Array(batchSize) { Array(OUTPUT_FEATURES) { FloatArray(numAnchors) } }
        } else {
            numAnchors = outputShape[1]
            outputArray = Array(batchSize) { Array(numAnchors) { FloatArray(OUTPUT_FEATURES) } }
        }

        inputBuffer = ByteBuffer.allocateDirect(1 * inHeight * inWidth * 3 * 4).apply { order(ByteOrder.nativeOrder()) }
        
        imageProcessorCameraPortrait = ImageProcessor.Builder().add(Rot90Op(3)).add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR)).add(NormalizeOp(0f, 255f)).add(CastOp(DataType.FLOAT32)).build()
        imageProcessorCameraPortraitFront = ImageProcessor.Builder().add(Rot90Op(1)).add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR)).add(NormalizeOp(0f, 255f)).add(CastOp(DataType.FLOAT32)).build()
        imageProcessorCameraLandscape = ImageProcessor.Builder().add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR)).add(NormalizeOp(0f, 255f)).add(CastOp(DataType.FLOAT32)).build()
        imageProcessorSingleImage = ImageProcessor.Builder().add(ResizeOp(inHeight, inWidth, ResizeOp.ResizeMethod.BILINEAR)).add(NormalizeOp(0f, 255f)).add(CastOp(DataType.FLOAT32)).build()
    }

    override suspend fun predict(bitmap: Bitmap, origWidth: Int, origHeight: Int, rotateForCamera: Boolean, isLandscape: Boolean): YOLOResult = mutex.withLock {
        t0 = System.nanoTime()
        val tensorImage = TensorImage(DataType.FLOAT32).apply { load(bitmap) }
        val processedImage = if (rotateForCamera) {
            if (isLandscape) imageProcessorCameraLandscape.process(tensorImage)
            else if (isFrontCamera) imageProcessorCameraPortraitFront.process(tensorImage)
            else imageProcessorCameraPortrait.process(tensorImage)
        } else imageProcessorSingleImage.process(tensorImage)
        
        inputBuffer.clear(); inputBuffer.put(processedImage.buffer); inputBuffer.rewind()
        interpreter.run(inputBuffer, outputArray)
        updateTiming()

        val rawDetections = postProcessPose(outputArray[0], numAnchors, confidenceThreshold, iouThreshold, origWidth, origHeight)
        val limitedDetections = rawDetections.take(numItemsThreshold)
        
        YOLOResult(
            origShape = Size(origWidth, origHeight),
            boxes = limitedDetections.map { it.box },
            keypointsList = limitedDetections.map { it.keypoints },
            speed = t2,
            fps = if (t4 > 0) 1.0 / t4 else 0.0,
            names = labels
        )
    }

    private fun postProcessPose(features: Array<FloatArray>, numAnchors: Int, confidenceThreshold: Float, iouThreshold: Float, origWidth: Int, origHeight: Int): List<PoseDetection> {
        val detections = mutableListOf<PoseDetection>()
        val (modelW, modelH) = modelInputSize
        val scaleX = origWidth.toFloat() / modelW
        val scaleY = origHeight.toFloat() / modelH

        for (j in 0 until numAnchors) {
            val conf = featureValue(features, 4, j)
            if (conf < confidenceThreshold) continue

            val cx = featureValue(features, 0, j) * modelW
            val cy = featureValue(features, 1, j) * modelH
            val w = featureValue(features, 2, j) * modelW
            val h = featureValue(features, 3, j) * modelH

            val rectF = RectF((cx - w / 2f) * scaleX, (cy - h / 2f) * scaleY, (cx + w / 2f) * scaleX, (cy + h / 2f) * scaleY)
            val normBox = RectF((cx - w / 2f) / modelW, (cy - h / 2f) / modelH, (cx + w / 2f) / modelW, (cy + h / 2f) / modelH)

            val kpArray = mutableListOf<Pair<Float, Float>>()
            val kpConfArray = mutableListOf<Float>()
            for (k in 0 until KEYPOINTS_COUNT) {
                val kx = featureValue(features, 5 + k * 3, j)
                val ky = featureValue(features, 5 + k * 3 + 1, j)
                val kC = featureValue(features, 5 + k * 3 + 2, j)
                
                val finalKx = if (kx <= 1.0f) kx * modelW * scaleX else kx * scaleX
                val finalKy = if (ky <= 1.0f) ky * modelH * scaleY else ky * scaleY
                kpArray.add(finalKx to finalKy)
                kpConfArray.add(kC)
            }

            detections.add(PoseDetection(
                Box(0, "person", conf, rectF, normBox),
                Keypoints(kpArray.map { it.first / origWidth to it.second / origHeight }, kpArray, kpConfArray)
            ))
        }
        return nmsPoseDetections(detections, iouThreshold)
    }

    private fun featureValue(features: Array<FloatArray>, fIdx: Int, aIdx: Int): Float =
        if (outputLayout == OutputLayout.FEATURES_FIRST) features[fIdx][aIdx] else features[aIdx][fIdx]

    private fun nmsPoseDetections(detections: List<PoseDetection>, iouThreshold: Float): List<PoseDetection> {
        val sorted = detections.filter { it.box.conf >= 0.25f }.sortedByDescending { it.box.conf }
        val picked = mutableListOf<PoseDetection>()
        val used = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (used[i]) continue
            picked.add(sorted[i])
            for (j in i + 1 until sorted.size) {
                if (!used[j] && iou(sorted[i].box.xywh, sorted[j].box.xywh) > iouThreshold) used[j] = true
            }
        }
        return picked
    }

    private fun iou(a: RectF, b: RectF): Float {
        val inter = RectF().apply { setIntersect(a, b) }
        val interArea = if (inter.isEmpty) 0f else inter.width() * inter.height()
        val unionArea = a.width() * a.height() + b.width() * b.height() - interArea
        return if (unionArea <= 0f) 0f else interArea / unionArea
    }

    private data class PoseDetection(val box: Box, val keypoints: Keypoints)
    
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
