package com.example.yolo.utils

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.RectF
import androidx.camera.core.ImageProxy
import com.example.yolo.model.Detection
import com.ultralytics.yolo.toAABB

object YoloUtils {

    fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val bitmap = if (image.format == android.graphics.ImageFormat.JPEG) {
            val buffer = image.planes[0].buffer
            val bytes = ByteArray(buffer.remaining())
            buffer.get(bytes)
            android.graphics.BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
        } else {
            val yBuffer = image.planes[0].buffer // Y
            val uBuffer = image.planes[1].buffer // U
            val vBuffer = image.planes[2].buffer // V

            val ySize = yBuffer.remaining()
            val uSize = uBuffer.remaining()
            val vSize = vBuffer.remaining()

            val nv21 = ByteArray(ySize + uSize + vSize)

            //U and V are swapped
            yBuffer.get(nv21, 0, ySize)
            vBuffer.get(nv21, ySize, vSize)
            uBuffer.get(nv21, ySize + vSize, uSize)

            val yuvImage = android.graphics.YuvImage(nv21, android.graphics.ImageFormat.NV21, image.width, image.height, null)
            val out = java.io.ByteArrayOutputStream()
            yuvImage.compressToJpeg(android.graphics.Rect(0, 0, yuvImage.width, yuvImage.height), 100, out)
            val imageBytes = out.toByteArray()
            android.graphics.BitmapFactory.decodeByteArray(imageBytes, 0, imageBytes.size)
        }

        // Rotate bitmap based on imageProxy orientation
        return rotateBitmap(bitmap, image.imageInfo.rotationDegrees)
    }

    fun rotateBitmap(bitmap: Bitmap, degrees: Int): Bitmap {
        val matrix = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    fun mapResult(result: com.ultralytics.yolo.YOLOResult): List<Detection> {
        val detections = mutableListOf<Detection>()
        
        // Handle Boxes (Detect, Pose, Segment)
        result.boxes.forEachIndexed { index, box ->
            detections.add(
                Detection(
                    boundingBox = box.xywhn,
                    label = box.cls,
                    confidence = box.conf,
                    keypoints = result.keypointsList.getOrNull(index),
                    masks = if (index == 0) result.masks else null // Usually combined mask is in result.masks
                )
            )
        }

        // Handle OBB
        result.obb.forEach { obbResult ->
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
        result.probs?.let { probs ->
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

    // Standard Non-Max Suppression (NMS) for YOLO
    fun nms(detections: List<Detection>, threshold: Float): List<Detection> {
        val sortedDetections = detections.sortedByDescending { it.confidence }
        val selectedDetections = mutableListOf<Detection>()
        val ignoredIndices = mutableSetOf<Int>()

        for (i in sortedDetections.indices) {
            if (i in ignoredIndices) continue
            val current = sortedDetections[i]
            selectedDetections.add(current)

            for (j in i + 1 until sortedDetections.size) {
                if (j in ignoredIndices) continue
                if (iou(current.boundingBox, sortedDetections[j].boundingBox) > threshold) {
                    ignoredIndices.add(j)
                }
            }
        }
        return selectedDetections
    }

    private fun iou(a: RectF, b: RectF): Float {
        val intersection = RectF()
        if (!intersection.setIntersect(a, b)) return 0f
        val intersectionArea = intersection.width() * intersection.height()
        val unionArea = (a.width() * a.height()) + (b.width() * b.height()) - intersectionArea
        return intersectionArea / unionArea
    }
}
