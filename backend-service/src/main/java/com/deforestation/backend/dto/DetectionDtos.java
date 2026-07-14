package com.deforestation.backend.dto;

import java.time.Instant;
import java.util.List;

import com.fasterxml.jackson.annotation.JsonProperty;

public class DetectionDtos {

    // Matches the JSON shape returned by our FastAPI inference service
    public record ClassProbability(
            @JsonProperty("class_name") String className,
            @JsonProperty("probability") double probability
    ) {}

    public record InferenceResponse(
            @JsonProperty("predicted_class") String predictedClass,
            @JsonProperty("confidence") double confidence,
            @JsonProperty("probabilities") List<ClassProbability> probabilities
    ) {}

    // What our own API returns to clients
    public record DetectionResponse(
            Long id,
            Double latitude,
            Double longitude,
            String predictedClass,
            Double confidence,
            Instant createdAt
    ) {}
}