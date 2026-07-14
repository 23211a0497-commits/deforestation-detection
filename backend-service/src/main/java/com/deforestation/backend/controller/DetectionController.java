package com.deforestation.backend.controller;

import java.util.List;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import com.deforestation.backend.dto.DetectionDtos.DetectionResponse;
import com.deforestation.backend.service.DetectionService;

@RestController
@RequestMapping("/api/v1/detections")
public class DetectionController {

    private final DetectionService detectionService;

    public DetectionController(DetectionService detectionService) {
        this.detectionService = detectionService;
    }

    @PostMapping(value = "/analyze", consumes = "multipart/form-data")
    public DetectionResponse analyze(
            @RequestParam("file") MultipartFile file,
            @RequestParam("latitude") double latitude,
            @RequestParam("longitude") double longitude
    ) {
        return detectionService.analyzeAndStore(file, latitude, longitude);
    }

    @GetMapping
    public List<DetectionResponse> getAll() {
        return detectionService.findAll();
    }
}
