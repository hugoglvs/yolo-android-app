package com.example.yolo.domain

import android.graphics.Bitmap
import android.util.Log
import com.example.yolo.model.Detection

class DefaultYoloDomainHandler : YoloDomainHandler {
    override fun onDetection(detections: List<Detection>) {
        if (detections.isNotEmpty()) {
            Log.d("YoloDomain", "Detected ${detections.size} objects")
            detections.forEach {
                Log.d("YoloDomain", "  - ${it.label}: ${it.confidence}")
            }
        }
    }

    override fun onResultGenerated(image: Bitmap, detections: List<Detection>) {
        Log.d("YoloDomain", "Final result generated with ${detections.size} detections")
    }
}
