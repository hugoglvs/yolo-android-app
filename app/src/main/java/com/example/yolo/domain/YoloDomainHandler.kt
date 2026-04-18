package com.example.yolo.domain

import android.graphics.Bitmap
import com.ultralytics.yolo.Detection

interface YoloDomainHandler {
    fun onDetection(detections: List<Detection>)
    fun onResultGenerated(image: Bitmap, detections: List<Detection>)
}
