package com.example.yolo.ui.screen

import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material3.*
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.yolo.manager.ModelManager

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    onBack: () -> Unit
) {
    val context = androidx.compose.ui.platform.LocalContext.current
    val selectedModel by ModelManager.selectedModel.collectAsStateWithLifecycle()
    val confidenceThreshold by ModelManager.confidenceThreshold.collectAsStateWithLifecycle()
    val iouThreshold by ModelManager.iouThreshold.collectAsStateWithLifecycle()
    
    val models = remember {
        context.assets.list("")?.filter { it.endsWith(".tflite") } ?: emptyList()
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = { Text("Settings") },
                navigationIcon = {
                    IconButton(onClick = onBack) {
                        Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
                    }
                }
            )
        }
    ) { padding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(16.dp)
        ) {
            Text(
                text = "Model Thresholds",
                style = MaterialTheme.typography.titleLarge
            )
            
            Spacer(modifier = Modifier.height(16.dp))

            // Confidence Slider
            Text(text = "Confidence: ${(confidenceThreshold * 100).toInt()}%")
            Slider(
                value = confidenceThreshold,
                onValueChange = { ModelManager.setConfidenceThreshold(it) },
                valueRange = 0.01f..1f,
                modifier = Modifier.fillMaxWidth()
            )

            Spacer(modifier = Modifier.height(8.dp))

            // IOU Slider
            Text(text = "IOU: ${(iouThreshold * 100).toInt()}%")
            Slider(
                value = iouThreshold,
                onValueChange = { ModelManager.setIouThreshold(it) },
                valueRange = 0.01f..1f,
                modifier = Modifier.fillMaxWidth()
            )

            Divider(modifier = Modifier.padding(vertical = 24.dp))

            Text(
                text = "Select YOLO Model",
                style = MaterialTheme.typography.titleLarge
            )

            LazyColumn(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 16.dp)
            ) {
                items(models.size) { index ->
                    val modelName = models[index]
                    ModelItem(
                        modelName = modelName,
                        isSelected = selectedModel?.name == modelName,
                        onClick = {
                            ModelManager.setModel(modelName)
                            onBack()
                        }
                    )
                }
            }
        }
    }
}

@Composable
fun ModelItem(modelName: String, isSelected: Boolean, onClick: () -> Unit) {
    Surface(
        onClick = onClick,
        modifier = Modifier.fillMaxWidth(),
        color = if (isSelected) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surface
    ) {
        Text(
            text = modelName,
            modifier = Modifier.padding(16.dp),
            style = MaterialTheme.typography.bodyLarge,
            color = if (isSelected) MaterialTheme.colorScheme.onPrimaryContainer else MaterialTheme.colorScheme.onSurface
        )
    }
}
