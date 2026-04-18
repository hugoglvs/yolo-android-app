package com.example.yolo.domain

import android.graphics.Bitmap
import com.example.yolo.model.Detection

interface YoloDomainHandler {
    fun onDetection(detections: List<Detection>)
    fun onResultGenerated(image: Bitmap, detections: List<Detection>)
}
