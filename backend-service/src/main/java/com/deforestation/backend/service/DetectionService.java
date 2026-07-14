package com.deforestation.backend.service;

import java.io.IOException;
import java.util.List;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.io.ByteArrayResource;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.util.LinkedMultiValueMap;
import org.springframework.util.MultiValueMap;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.multipart.MultipartFile;

import com.deforestation.backend.dto.DetectionDtos.DetectionResponse;
import com.deforestation.backend.dto.DetectionDtos.InferenceResponse;
import com.deforestation.backend.entity.DetectionResult;
import com.deforestation.backend.repository.DetectionResultRepository;

@Service
public class DetectionService {

    private final RestTemplate restTemplate;
    private final DetectionResultRepository repository;
    private final String inferenceServiceUrl;

    public DetectionService(
            RestTemplate restTemplate,
            DetectionResultRepository repository,
            @Value("${inference.service.url}") String inferenceServiceUrl
    ) {
        this.restTemplate = restTemplate;
        this.repository = repository;
        this.inferenceServiceUrl = inferenceServiceUrl;
    }

    public DetectionResponse analyzeAndStore(MultipartFile image, double latitude, double longitude) {
        InferenceResponse inference = callInferenceService(image);

        DetectionResult result = new DetectionResult(
                latitude,
                longitude,
                inference.predictedClass(),
                inference.confidence(),
                image.getOriginalFilename()
        );
        DetectionResult saved = repository.save(result);

        return toResponse(saved);
    }

    private InferenceResponse callInferenceService(MultipartFile image) {
        try {
            HttpHeaders headers = new HttpHeaders();
            headers.setContentType(MediaType.MULTIPART_FORM_DATA);

            MultiValueMap<String, Object> body = new LinkedMultiValueMap<>();
            ByteArrayResource fileResource = new ByteArrayResource(image.getBytes()) {
                @Override
                public String getFilename() {
                    return image.getOriginalFilename();
                }
            };
            body.add("file", fileResource);

            HttpEntity<MultiValueMap<String, Object>> requestEntity = new HttpEntity<>(body, headers);

            return restTemplate.postForObject(
                    inferenceServiceUrl + "/predict",
                    requestEntity,
                    InferenceResponse.class
            );
        } catch (IOException e) {
            throw new RuntimeException("Failed to read uploaded image", e);
        }
    }

    public List<DetectionResponse> findAll() {
        return repository.findAll().stream().map(this::toResponse).toList();
    }

    private DetectionResponse toResponse(DetectionResult r) {
        return new DetectionResponse(
                r.getId(), r.getLatitude(), r.getLongitude(),
                r.getPredictedClass(), r.getConfidence(), r.getCreatedAt()
        );
    }
}