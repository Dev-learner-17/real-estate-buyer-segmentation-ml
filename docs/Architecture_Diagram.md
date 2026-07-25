# Architecture Diagram

```mermaid
graph TD
    RawData[Raw Data<br/>clients.csv, properties.csv] -->|Ingestion| Validation[Data Validation<br/>Pandera/Pydantic]
    Validation -->|Clean Data| FeatureEng[Feature Engineering]
    FeatureEng -->|Features & Targets| ModelTraining[Model Training<br/>train_models_v2]
    ModelTraining -->|Candidates| ModelBenchmarking[Model Benchmarking<br/>Champion/Challenger]
    ModelBenchmarking -->|Promote/Reject| MLflowRegistry[MLflow Registry]
    
    MLflowRegistry --> ModelA[Model A<br/>Property Price]
    MLflowRegistry --> ModelB[Model B<br/>Premium Detector]
    MLflowRegistry --> ModelC[Model C<br/>Buyer Segment]
    
    ModelA --> Inference[Inference API]
    ModelB --> Inference
    ModelC --> Inference
    
    Inference -->|Logs| InferenceLogs[Inference Logs]
    InferenceLogs -->|Batches| Evidently[Evidently Monitoring]
    Evidently -->|Metrics & Drift| Streamlit[Streamlit Dashboard]
    
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef highlight fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef models fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    
    class RawData,Validation,FeatureEng,ModelTraining highlight;
    class ModelA,ModelB,ModelC models;
```
