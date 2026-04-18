package com.example.yolo

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.lifecycle.lifecycleScope
import com.example.yolo.manager.ModelManager
import com.example.yolo.ui.theme.YoloAppTheme
import com.example.yolo.ui.navigation.AppNavigation
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        
        // Initialize default model if none selected
        lifecycleScope.launch {
            if (ModelManager.selectedModel.value == null) {
                val models = assets.list("")?.filter { it.endsWith(".tflite") } ?: emptyList()
                if (models.isNotEmpty()) {
                    // Prefer OBB model if available for this specific project
                    val defaultModel = models.find { it.contains("obb") } ?: models.first()
                    ModelManager.setModel(defaultModel)
                }
            }
        }

        setContent {
            YoloAppTheme {
                AppNavigation()
            }
        }
    }
}
