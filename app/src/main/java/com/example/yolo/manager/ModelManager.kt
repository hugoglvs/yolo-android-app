package com.example.yolo.manager

import com.ultralytics.yolo.YOLOTask
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

data class ModelConfig(
    val name: String,
    val task: YOLOTask
)

object ModelManager {
    private val _selectedModel = MutableStateFlow<ModelConfig?>(null)
    val selectedModel: StateFlow<ModelConfig?> = _selectedModel.asStateFlow()

    private val _confidenceThreshold = MutableStateFlow(0.25f)
    val confidenceThreshold: StateFlow<Float> = _confidenceThreshold.asStateFlow()

    private val _iouThreshold = MutableStateFlow(0.7f)
    val iouThreshold: StateFlow<Float> = _iouThreshold.asStateFlow()

    fun setModel(modelName: String) {
        val task = when {
            modelName.contains("obb", ignoreCase = true) -> YOLOTask.OBB
            modelName.contains("pose", ignoreCase = true) -> YOLOTask.POSE
            modelName.contains("seg", ignoreCase = true) -> YOLOTask.SEGMENT
            modelName.contains("cls", ignoreCase = true) -> YOLOTask.CLASSIFY
            else -> YOLOTask.DETECT
        }
        _selectedModel.value = ModelConfig(modelName, task)
    }

    fun setConfidenceThreshold(value: Float) {
        _confidenceThreshold.value = value
    }

    fun setIouThreshold(value: Float) {
        _iouThreshold.value = value
    }
}
