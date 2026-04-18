// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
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

class ObjectDetector(
    context: Context,
    modelPath: String,
    override var labels: List<String>,
    private val useGpu: Boolean = true,
    private var numItemsThreshold: Int = 30,
    private val customOptions: Interpreter.Options? = null
) : BasePredictor() {
    private var out1 = 0
    private var out2 = 0
    private lateinit var imageProcessorCameraPortrait: ImageProcessor
    private lateinit var imageProcessorCameraPortraitFront: ImageProcessor
    private lateinit var imageProcessorCameraLandscape: ImageProcessor
    private lateinit var imageProcessorSingleImage: ImageProcessor

    private lateinit var rawOutput: Array<Array<FloatArray>>
    private lateinit var inputBuffer: ByteBuffer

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
                Log.e("ObjectDetector", "GPU delegate creation failed", e)
            }
        }

        try {
            interpreter = Interpreter(modelBuffer, options)
        } catch (e: Exception) {
            Log.e("ObjectDetector", "Failed to initialize interpreter with GPU, falling back to CPU", e)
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
        out1 = outputShape[1] // 84
        out2 = outputShape[2] // 8400

        rawOutput = Array(1) { Array(out1) { FloatArray(out2) } }
        
        inputBuffer = ByteBuffer.allocateDirect(1 * inHeight * inWidth * 3 * 4).apply {
            order(ByteOrder.nativeOrder())
        }

        imageProcessorCameraPortrait = ImageProcessor.Builder()
            .add(Rot90Op(3))
            .add(ResizeOp(inputSize.height, inputSize.width, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()
            
        imageProcessorCameraPortraitFront = ImageProcessor.Builder()
            .add(Rot90Op(1))
            .add(ResizeOp(inputSize.height, inputSize.width, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()
            
        imageProcessorCameraLandscape = ImageProcessor.Builder()
            .add(ResizeOp(inputSize.height, inputSize.width, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()
            
        imageProcessorSingleImage = ImageProcessor.Builder()
            .add(ResizeOp(inputSize.height, inputSize.width, ResizeOp.ResizeMethod.BILINEAR))
            .add(NormalizeOp(0f, 255f))
            .add(CastOp(DataType.FLOAT32))
            .build()
    }

    override suspend fun predict(bitmap: Bitmap, origWidth: Int, origHeight: Int, rotateForCamera: Boolean, isLandscape: Boolean): YOLOResult = mutex.withLock {
        val overallStartTime = System.nanoTime()
        val tensorImage = TensorImage(DataType.FLOAT32)
        tensorImage.load(bitmap)

        inputBuffer.clear()
        val processedImage = if (rotateForCamera) {
            if (isLandscape) imageProcessorCameraLandscape.process(tensorImage)
            else if (isFrontCamera) imageProcessorCameraPortraitFront.process(tensorImage)
            else imageProcessorCameraPortrait.process(tensorImage)
        } else {
            imageProcessorSingleImage.process(tensorImage)
        }
        
        inputBuffer.put(processedImage.buffer)
        inputBuffer.rewind()
        
        interpreter.run(inputBuffer, rawOutput)
        updateTiming()

        val boxes = postProcessKotlin(rawOutput[0], origWidth, origHeight)

        YOLOResult(
            origShape = Size(origWidth, origHeight),
            boxes = boxes,
            speed = (System.nanoTime() - overallStartTime) / 1_000_000.0,
            fps = if (t4 > 0.0) 1.0 / t4 else 0.0,
            names = labels
        )
    }

    private fun postProcessKotlin(output: Array<FloatArray>, origWidth: Int, origHeight: Int): List<Box> {
        val numClasses = labels.size
        val detections = mutableListOf<Box>()

        for (i in 0 until out2) {
            var maxConf = -1.0f
            var classIdx = -1
            
            for (j in 4 until 4 + numClasses) {
                if (output[j][i] > maxConf) {
                    maxConf = output[j][i]
                    classIdx = j - 4
                }
            }

            if (maxConf > CONFIDENCE_THRESHOLD) {
                val cx = output[0][i]
                val cy = output[1][i]
                val w = output[2][i]
                val h = output[3][i]
                
                val x = cx - w / 2
                val y = cy - h / 2
                
                val rect = RectF(x * origWidth, y * origHeight, (x + w) * origWidth, (y + h) * origHeight)
                val normRect = RectF(x, y, x + w, y + h)
                
                detections.add(Box(classIdx, labels.getOrElse(classIdx) { "Unknown" }, maxConf, rect, normRect))
            }
        }

        return nms(detections, IOU_THRESHOLD).take(numItemsThreshold)
    }

    private fun nms(boxes: List<Box>, threshold: Float): List<Box> {
        val sorted = boxes.sortedByDescending { it.conf }
        val selected = mutableListOf<Box>()
        val active = BooleanArray(sorted.size) { true }
        
        for (i in sorted.indices) {
            if (!active[i]) continue
            val boxA = sorted[i]
            selected.add(boxA)
            for (j in i + 1 until sorted.size) {
                if (!active[j]) continue
                if (iou(boxA.xywhn, sorted[j].xywhn) > threshold) {
                    active[j] = false
                }
            }
        }
        return selected
    }

    private fun iou(a: RectF, b: RectF): Float {
        val intersection = RectF()
        if (!intersection.setIntersect(a, b)) return 0f
        val interArea = intersection.width() * intersection.height()
        val unionArea = (a.width() * a.height()) + (b.width() * b.height()) - interArea
        return interArea / unionArea
    }

    private fun loadLabelsFromFlatbuffers(buf: MappedByteBuffer): Boolean = try {
        val extractor = MetadataExtractor(buf)
        val files = extractor.associatedFileNames
        if (!files.isNullOrEmpty()) {
            for (fileName in files) {
                extractor.getAssociatedFile(fileName)?.use { stream ->
                    val fileString = String(stream.readBytes(), Charsets.UTF_8)
                    val yaml = Yaml()
                    @Suppress("UNCHECKED_CAST")
                    val data = yaml.load<Map<String, Any>>(fileString)
                    if (data != null && data.containsKey("names")) {
                        val namesMap = data["names"] as? Map<Int, String>
                        if (namesMap != null) {
                            labels = namesMap.values.toList()
                            return true
                        }
                    }
                }
            }
        }
        false
    } catch (e: Exception) {
        false
    }
}
