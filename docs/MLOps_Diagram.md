# MLOps & CI/CD Diagram

```mermaid
graph TD
    Trigger[Scheduled Retraining Trigger<br/>or Drift Alert] --> DataExtract[Fetch Latest Data]
    DataExtract --> Validation[Data Validation]
    
    Validation -->|Fails| Alert[Send Slack/Email Alert]
    Validation -->|Passes| TrainingPipeline[Run train_models_v2.py]
    
    TrainingPipeline --> MLflowLog[Log Params, Metrics & Models<br/>to MLflow Tracking]
    
    MLflowLog --> EvalA[Evaluate Model A<br/>candidate_r2 > prod_r2 + 0.002]
    MLflowLog --> EvalB[Evaluate Model B<br/>Experimental Only]
    MLflowLog --> EvalC[Evaluate Model C<br/>candidate_f1 > prod_f1 + 0.002]
    
    EvalA -->|Passes| PromoteA[Promote to Production<br/>Archive Old Prod]
    EvalA -->|Fails| RejectA[Archive Candidate]
    
    EvalB --> StagingB[Move to Staging]
    
    EvalC -->|Passes| PromoteC[Promote to Production<br/>Archive Old Prod]
    EvalC -->|Fails| RejectC[Archive Candidate]
    
    classDef default fill:#f9f9f9,stroke:#333,stroke-width:2px;
    classDef highlight fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef alert fill:#ffebee,stroke:#c62828,stroke-width:2px;
    classDef success fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    
    class Trigger,DataExtract,Validation highlight;
    class Alert,RejectA,RejectC alert;
    class PromoteA,PromoteC success;
```
