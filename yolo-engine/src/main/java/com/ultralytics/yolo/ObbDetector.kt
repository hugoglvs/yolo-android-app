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

class ObbDetector(
    context: Context,
    modelPath: String,
    override var labels: List<String>,
    private val useGpu: Boolean = true,
    private var numItemsThreshold: Int = 30,
    private val customOptions: Interpreter.Options? = null
) : BasePredictor() {
    
    private val interpreterOptions: Interpreter.Options = (customOptions ?: Interpreter.Options()).apply {
        if (customOptions == null) {
            setNumThreads(Runtime.getRuntime().availableProcessors())
        }
        if (useGpu) {
            try {
                addDelegate(GpuDelegate())
            } catch (e: Exception) {
                Log.e("ObbDetector", "GPU delegate error: ${e.message}")
            }
        }
    }

    private lateinit var imageProcessorCameraPortrait: ImageProcessor
    private lateinit var imageProcessorCameraPortraitFront: ImageProcessor
    private lateinit var imageProcessorCameraLandscape: ImageProcessor
    private lateinit var imageProcessorSingleImage: ImageProcessor
    
    private lateinit var inputBuffer: ByteBuffer
    private lateinit var rawOutput: Array<Array<FloatArray>>
    private lateinit var transposedOutput: Array<FloatArray>
    
    private var outBatch = 0
    private var outChannels = 0
    private var outAnchors = 0

    init {
        val modelBuffer = YOLOUtils.loadModelFile(context, modelPath)

        val loadedLabels = YOLOFileUtils.loadLabelsFromAppendedZip(context, modelPath)
        if (loadedLabels != null) {
            this.labels = loadedLabels
        } else if (loadLabelsFromFlatbuffers(modelBuffer)) {
            // Labels loaded
        }

        try {
            interpreter = Interpreter(modelBuffer, interpreterOptions)
        } catch (e: Exception) {
            Log.e("ObbDetector", "Failed to initialize interpreter with GPU, falling back to CPU", e)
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
        
        val outShape = interpreter.getOutputTensor(0).shape()
        outBatch = outShape[0]
        outChannels = outShape[1]
        outAnchors = outShape[2]
        
        rawOutput = Array(outBatch) {
            Array(outChannels) { FloatArray(outAnchors) }
        }
        
        transposedOutput = Array(outAnchors) {
            FloatArray(outChannels)
        }
        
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
        this.numItemsThreshold = n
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

        interpreter.run(inputBuffer, rawOutput)
        updateTiming()

        for (i in 0 until outAnchors) {
            for (c in 0 until outChannels) {
                transposedOutput[i][c] = rawOutput[0][c][i]
            }
        }

        val obbDetections = postProcessOBB(
            detections2D = transposedOutput,
            confidenceThreshold = CONFIDENCE_THRESHOLD,
            iouThreshold = IOU_THRESHOLD
        )
        
        val limitedDetections = obbDetections.take(numItemsThreshold)

        YOLOResult(
            origShape = Size(origWidth, origHeight),
            obb = limitedDetections,
            speed = t2,
            fps = if (t4 > 0) 1.0 / t4 else 0.0,
            names = labels
        )
    }

    private fun postProcessOBB(
        detections2D: Array<FloatArray>,
        confidenceThreshold: Float,
        iouThreshold: Float
    ): List<OBBResult> {
        val anchorsCount = detections2D.size
        val numClasses = labels.size
        val detections = mutableListOf<DetectionData>()

        for (i in 0 until anchorsCount) {
            val data = detections2D[i]
            var bestScore = 0f
            var bestClass = 0
            for (c in 0 until numClasses) {
                val score = data[4 + c]
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }

            if (bestScore >= confidenceThreshold) {
                val cx = data[0]
                val cy = data[1]
                val w  = data[2]
                val h  = data[3]
                val angle = if (4 + numClasses < data.size) data[4 + numClasses] else 0f
                detections.add(DetectionData(OBB(cx, cy, w, h, angle), bestScore, bestClass))
            }
        }

        val keepIndices = nonMaxSuppressionOBB(detections.map { it.obb }, detections.map { it.score }, iouThreshold)

        return keepIndices.map { idx ->
            val d = detections[idx]
            OBBResult(
                box = d.obb,
                confidence = d.score,
                cls = labels.getOrElse(d.cls) { "Unknown" },
                index = d.cls
            )
        }
    }

    private data class DetectionData(val obb: OBB, val score: Float, val cls: Int)

    private fun nonMaxSuppressionOBB(
        boxes: List<OBB>,
        scores: List<Float>,
        iouThreshold: Float
    ): List<Int> {
        val sortedIndices = scores.indices.sortedByDescending { scores[it] }
        val keep = mutableListOf<Int>()
        val active = BooleanArray(boxes.size) { true }
        val infoList = boxes.map { OBBInfo(it) }

        for (i in sortedIndices.indices) {
            val idx = sortedIndices[i]
            if (!active[idx]) continue
            keep.add(idx)
            val boxA = infoList[idx]
            for (j in (i + 1) until sortedIndices.size) {
                val idxB = sortedIndices[j]
                if (!active[idxB]) continue
                val boxB = infoList[idxB]
                if (boxA.aabbIntersect(boxB)) {
                    val iouVal = boxA.iou(boxB)
                    if (iouVal > iouThreshold) {
                        active[idxB] = false
                    }
                }
            }
        }
        return keep
    }

    private data class OBBInfo(
        val obb: OBB,
        val polygon: List<PointF>,
        val area: Float,
        val aabb: RectF
    ) {
        constructor(obb: OBB) : this(obb, obb.toPolygon(), obb.area, obb.toAABB())

        fun iou(other: OBBInfo): Float {
            val interPoly = polygonIntersection(polygon, other.polygon)
            val interArea = polygonArea(interPoly)
            val unionArea = area + other.area - interArea
            if (unionArea <= 0f) return 0f
            return interArea / unionArea
        }

        fun aabbIntersect(other: OBBInfo): Boolean {
            return RectF.intersects(this.aabb, other.aabb)
        }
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

    companion object {
        private fun polygonIntersection(subject: List<PointF>, clip: List<PointF>): List<PointF> {
            var outputList = subject
            if (outputList.isEmpty()) return emptyList()
            val clipClosed = if (clip.isNotEmpty() && clip.first() == clip.last()) clip else clip + clip.first()
            for (i in 0 until (clipClosed.size - 1)) {
                val p1 = clipClosed[i]; val p2 = clipClosed[i + 1]
                val inputList = outputList; outputList = mutableListOf()
                if (inputList.isEmpty()) break
                val inputClosed = if (inputList.isNotEmpty() && inputList.first() == inputList.last()) inputList else inputList + inputList.first()
                for (j in 0 until (inputClosed.size - 1)) {
                    val current = inputClosed[j]; val next = inputClosed[j + 1]
                    val currentInside = isInside(current, p1, p2); val nextInside = isInside(next, p1, p2)
                    if (currentInside && nextInside) { outputList.add(next) }
                    else if (currentInside && !nextInside) { computeIntersection(current, next, p1, p2)?.let { outputList.add(it) } }
                    else if (!currentInside && nextInside) { computeIntersection(current, next, p1, p2)?.let { outputList.add(it) }; outputList.add(next) }
                }
            }
            return outputList
        }

        private fun isInside(point: PointF, p1: PointF, p2: PointF): Boolean {
            return (p2.x - p1.x) * (point.y - p1.y) - (p2.y - p1.y) * (point.x - p1.x) >= 0f
        }

        private fun computeIntersection(p1: PointF, p2: PointF, clipStart: PointF, clipEnd: PointF): PointF? {
            val x1 = p1.x; val y1 = p1.y; val x2 = p2.x; val y2 = p2.y
            val x3 = clipStart.x; val y3 = clipStart.y; val x4 = clipEnd.x; val y4 = clipEnd.y
            val denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
            if (kotlin.math.abs(denom) < 1e-7) return null
            val t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
            return PointF(x1 + t * (x2 - x1), y1 + t * (y2 - y1))
        }

        private fun polygonArea(poly: List<PointF>): Float {
            if (poly.size < 3) return 0f
            var area = 0f
            for (i in 0 until (poly.size - 1)) area += (poly[i].x * poly[i + 1].y) - (poly[i + 1].x * poly[i].y)
            area += (poly.last().x * poly.first().y) - (poly.first().x * poly.last().y)
            return kotlin.math.abs(area) * 0.5f
        }
    }
}

fun OBB.toAABB(): RectF {
    val poly = toPolygon()
    var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
    var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
    for (pt in poly) {
        if (pt.x < minX) minX = pt.x; if (pt.x > maxX) maxX = pt.x
        if (pt.y < minY) minY = pt.y; if (pt.y > maxY) maxY = pt.y
    }
    return RectF(minX, minY, maxX, maxY)
}
