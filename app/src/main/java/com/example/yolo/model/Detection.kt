package com.example.yolo.model

import android.graphics.RectF
import com.ultralytics.yolo.OBB
import com.ultralytics.yolo.Keypoints
import com.ultralytics.yolo.Masks
import com.ultralytics.yolo.Probs

data class Detection(
    val boundingBox: RectF,
    val label: String,
    val confidence: Float,
    val obb: OBB? = null,
    val keypoints: Keypoints? = null,
    val masks: Masks? = null,
    val probs: Probs? = null
)
