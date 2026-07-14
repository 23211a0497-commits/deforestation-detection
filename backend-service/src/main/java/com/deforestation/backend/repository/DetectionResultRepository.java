package com.deforestation.backend.repository;

import org.springframework.data.jpa.repository.JpaRepository;

import com.deforestation.backend.entity.DetectionResult;

public interface DetectionResultRepository extends JpaRepository<DetectionResult, Long> {
}