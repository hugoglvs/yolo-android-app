// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.content.Context
import android.graphics.Bitmap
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

class Classifier(
    context: Context,
    modelPath: String,
    override var labels: List<String> = emptyList(),
    private val useGpu: Boolean = true,
    private val customOptions: Interpreter.Options? = null,
    private val classifierOptions: Map<String, Any>? = null
) : BasePredictor() {

    private var numClass: Int = 0
    private lateinit var imageProcessorCameraPortrait: ImageProcessor
    private lateinit var imageProcessorCameraPortraitFront: ImageProcessor
    private lateinit var imageProcessorCameraLandscape: ImageProcessor
    private lateinit var imageProcessorSingleImage: ImageProcessor

    init {
        val modelBuffer = YOLOUtils.loadModelFile(context, modelPath)
        val loadedLabels = YOLOFileUtils.loadLabelsFromAppendedZip(context, modelPath)
        if (loadedLabels != null) this.labels = loadedLabels else loadLabelsFromFlatbuffers(modelBuffer)

        val options = (customOptions ?: Interpreter.Options()).apply {
            if (customOptions == null) setNumThreads(4)
        }

        if (useGpu) {
            try {
                val delegate = GpuDelegate()
                options.addDelegate(delegate)
                delegates.add(delegate)
            } catch (e: Exception) {
                Log.e("Classifier", "GPU delegate creation failed", e)
            }
        }

        try {
            interpreter = Interpreter(modelBuffer, options)
        } catch (e: Exception) {
            Log.e("Classifier", "Failed to initialize interpreter with GPU, falling back to CPU", e)
            delegates.forEach { 
                try { (it as? AutoCloseable)?.close() } catch (ce: Exception) { }
            }
            delegates.clear()
            
            val cpuOptions = Interpreter.Options().apply {
                setNumThreads(4)
            }
            interpreter = Interpreter(modelBuffer, cpuOptions)
        }

        val inputShape = interpreter.getInputTensor(0).shape()
        val inHeight = inputShape[1]
        val inWidth = inputShape[2]

        inputSize = Size(inWidth, inHeight)
        modelInputSize = Pair(inWidth, inHeight)
        numClass = interpreter.getOutputTensor(0).shape()[1]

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

        val outputArray = Array(1) { FloatArray(numClass) }
        interpreter.run(processedImage.buffer, outputArray)
        updateTiming()

        val sorted = outputArray[0].mapIndexed { i, s -> i to s }.sortedByDescending { it.second }
        val top1 = sorted.first()
        val top5 = sorted.take(5)

        YOLOResult(
            origShape = Size(origWidth, origHeight),
            probs = Probs(
                labels.getOrElse(top1.first) { "Unknown" },
                top5.map { labels.getOrElse(it.first) { "Unknown" } },
                top1.second,
                top5.map { it.second },
                top1.first,
                top5.map { it.first }
            ),
            speed = t2,
            fps = if (t4 > 0) 1.0 / t4 else 0.0,
            names = labels
        )
    }
    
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
