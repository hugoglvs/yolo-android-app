// Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

package com.ultralytics.yolo

import android.graphics.Bitmap
import android.graphics.PointF
import android.graphics.RectF

data class YOLOResult(
    val origShape: Size,
    val boxes: List<Box> = emptyList(),
    val masks: Masks? = null,
    val probs: Probs? = null,
    val keypointsList: List<Keypoints> = emptyList(),
    val obb: List<OBBResult> = emptyList(),
    val annotatedImage: Bitmap? = null,
    val speed: Double,
    val fps: Double? = null,
    val originalImage: Bitmap? = null,
    val names: List<String>
) {
    fun toDetections(): List<Detection> {
        val detections = mutableListOf<Detection>()
        
        // Handle Boxes (Detect, Pose, Segment)
        boxes.forEachIndexed { index, box ->
            detections.add(
                Detection(
                    boundingBox = box.xywhn,
                    label = box.cls,
                    confidence = box.conf,
                    keypoints = keypointsList.getOrNull(index),
                    masks = if (index == 0) masks else null
                )
            )
        }

        // Handle OBB
        obb.forEach { obbResult ->
            detections.add(
                Detection(
                    boundingBox = obbResult.box.toAABB(),
                    label = obbResult.cls,
                    confidence = obbResult.confidence,
                    obb = obbResult.box
                )
            )
        }

        // Handle Classification
        probs?.let { probs ->
            detections.add(
                Detection(
                    boundingBox = RectF(0f, 0f, 1f, 1f),
                    label = probs.top1Label,
                    confidence = probs.top1Conf,
                    probs = probs
                )
            )
        }

        return detections
    }
}

data class Detection(
    val boundingBox: RectF,
    val label: String,
    val confidence: Float,
    val obb: OBB? = null,
    val keypoints: Keypoints? = null,
    val masks: Masks? = null,
    val probs: Probs? = null
)

data class Box(
    var index: Int,
    var cls: String,
    var conf: Float,
    val xywh: RectF,    // Real image coordinates
    val xywhn: RectF    // Normalized coordinates (0~1)
)

data class Masks(
    val masks: List<List<List<Float>>>, // Individual probability maps (matrix list)
    val combinedMask: Bitmap?           // Combined mask image
)

data class Probs(
    var top1Label: String,
    var top5Labels: List<String>,
    var top1Conf: Float,
    var top5Confs: List<Float>,
    var top1Index: Int,
    var top5Indices: List<Int>
)

data class Keypoints(
    val xyn: List<Pair<Float, Float>>,
    val xy: List<Pair<Float, Float>>,
    val conf: List<Float>
)

data class OBBResult(
    val box: OBB,
    val confidence: Float,
    val cls: String,
    val index: Int
)

data class Size(val width: Int, val height: Int)

data class OBB(val cx: Float, val cy: Float, val w: Float, val h: Float, val angle: Float) {
    val area: Float get() = w * h
    
    fun toPolygon(): List<PointF> {
        val cos = kotlin.math.cos(angle.toDouble()).toFloat()
        val sin = kotlin.math.sin(angle.toDouble()).toFloat()
        val halfW = w / 2
        val halfH = h / 2
        
        return listOf(
            rotatePoint(-halfW, -halfH, cos, sin),
            rotatePoint(halfW, -halfH, cos, sin),
            rotatePoint(halfW, halfH, cos, sin),
            rotatePoint(-halfW, halfH, cos, sin)
        )
    }
    
    private fun rotatePoint(px: Float, py: Float, cos: Float, sin: Float): PointF {
        return PointF(cx + px * cos - py * sin, cy + px * sin + py * cos)
    }
}

fun OBB.toAABB(): RectF {
    val poly = toPolygon()
    var minX = Float.POSITIVE_INFINITY
    var maxX = Float.NEGATIVE_INFINITY
    var minY = Float.POSITIVE_INFINITY
    var maxY = Float.NEGATIVE_INFINITY
    for (pt in poly) {
        if (pt.x < minX) minX = pt.x
        if (pt.x > maxX) maxX = pt.x
        if (pt.y < minY) minY = pt.y
        if (pt.y > maxY) maxY = pt.y
    }
    return RectF(minX, minY, maxX, maxY)
}
