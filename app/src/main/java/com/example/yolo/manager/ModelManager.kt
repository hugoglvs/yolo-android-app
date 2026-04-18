package com.example.yolo.manager

import android.content.Context
import android.util.Log
import com.ultralytics.yolo.Predictor
import com.ultralytics.yolo.YOLO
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

    private var currentPredictor: Predictor? = null

    fun getPredictor(context: Context): Predictor? {
        val config = _selectedModel.value ?: return null
        
        // If we already have the right predictor, return it
        val predictor = currentPredictor
        if (predictor != null && predictor.labels.isNotEmpty()) {
             // Basic check to see if it's initialized. 
             // In a more complex app, we'd check if the model name matches.
             return predictor
        }

        // Otherwise, create a new one and close the old one
        try {
            Log.d("ModelManager", "Creating new predictor for ${config.name}")
            currentPredictor?.close()
            // Disable GPU for stability, Pixel 7A Tensor G2 CPU is fast enough
            currentPredictor = YOLO.create(context, config.name, config.task, useGpu = false)
            
            // Apply current thresholds
            currentPredictor?.setConfidenceThreshold(_confidenceThreshold.value.toDouble())
            currentPredictor?.setIouThreshold(_iouThreshold.value.toDouble())
            
            return currentPredictor
        } catch (e: Exception) {
            Log.e("ModelManager", "Failed to create predictor", e)
            return null
        }
    }

    fun setModel(modelName: String) {
        val task = when {
            modelName.contains("obb", ignoreCase = true) -> YOLOTask.OBB
            modelName.contains("pose", ignoreCase = true) -> YOLOTask.POSE
            modelName.contains("seg", ignoreCase = true) -> YOLOTask.SEGMENT
            modelName.contains("cls", ignoreCase = true) -> YOLOTask.CLASSIFY
            else -> YOLOTask.DETECT
        }
        _selectedModel.value = ModelConfig(modelName, task)
        // Invalidate current predictor so it's recreated on next getPredictor call
        currentPredictor?.close()
        currentPredictor = null
    }

    fun setConfidenceThreshold(value: Float) {
        _confidenceThreshold.value = value
        currentPredictor?.setConfidenceThreshold(value.toDouble())
    }

    fun setIouThreshold(value: Float) {
        _iouThreshold.value = value
        currentPredictor?.setIouThreshold(value.toDouble())
    }
    
    fun close() {
        currentPredictor?.close()
        currentPredictor = null
    }
}
