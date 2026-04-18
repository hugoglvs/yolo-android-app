package com.ultralytics.yolo

import android.content.Context
import org.tensorflow.lite.Interpreter

object YOLO {
    fun create(
        context: Context,
        modelPath: String,
        task: YOLOTask,
        labels: List<String> = emptyList(),
        useGpu: Boolean = true,
        customOptions: Interpreter.Options? = null
    ): Predictor {
        return when (task) {
            YOLOTask.DETECT -> ObjectDetector(context, modelPath, labels, useGpu, 30, customOptions)
            YOLOTask.CLASSIFY -> Classifier(context, modelPath, labels, useGpu, customOptions)
            YOLOTask.SEGMENT -> Segmenter(context, modelPath, labels, useGpu, 30, customOptions)
            YOLOTask.POSE -> PoseEstimator(context, modelPath, labels, useGpu, 0.25f, 0.7f, 30, customOptions)
            YOLOTask.OBB -> ObbDetector(context, modelPath, labels, useGpu, 30, customOptions)
        }
    }
}
