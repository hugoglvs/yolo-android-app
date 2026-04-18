package com.example.yolo.manager

import com.example.yolo.model.AppMode
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

object ModeManager {
    private val _mode = MutableStateFlow(AppMode.LIVE)
    val mode: StateFlow<AppMode> = _mode.asStateFlow()

    fun setMode(newMode: AppMode) {
        _mode.value = newMode
    }
}
