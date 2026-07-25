# Enterprise Architecture Diagrams

## 1. System Context Diagram
```mermaid
graph TD
    User([Executive/Analyst])
    Streamlit[Streamlit Dashboard\nFrontend]
    FastAPI[FastAPI Service\nBackend API]
    Data[Parquet/CSV Data Store]
    Logs[Log Files]
    Config[Config / Users YAML]
    
    User -->|Views/Interacts| Streamlit
    Streamlit -->|Fetches Data| FastAPI
    FastAPI -->|Reads| Data
    Streamlit -->|Reads Auth| Config
    Streamlit -->|Writes| Logs
    FastAPI -->|Writes| Logs
```

## 2. Component Architecture Diagram
```mermaid
graph TD
    subgraph Frontend Layer
        App[app.py\nAuth Entrypoint]
        Pages[pages/*.py\nUI Modules]
        Cards[components/kpi_cards.py]
        Charts[components/charts.py]
    end
    
    subgraph Logic Layer
        DataLoader[utils/data_loader.py]
        Alerts[utils/alerts.py]
        Storytelling[utils/storytelling.py]
        Metrics[utils/metrics.py]
        Wrapper[utils/wrapper.py]
    end
    
    subgraph Backend Layer
        API[api/main.py]
        Routers[api/routers/]
    end
    
    App --> Pages
    Pages --> Cards
    Pages --> Charts
    Pages --> Wrapper
    Pages --> DataLoader
    Pages --> Alerts
    Pages --> Storytelling
    Pages --> Metrics
    
    DataLoader --> API
```

## 3. Data Flow Diagram
```mermaid
graph LR
    Raw[Raw Parquet Data] --> DL[Data Loader Module]
    DL --> Cache[Streamlit Cache]
    Cache --> Filters[Global Filter Engine]
    Filters --> UI[Page Visualizations]
    Filters --> Analytics[Metrics & Alerts Engine]
    Analytics --> UI
    UI --> PDF[PDF Export]
```

## 4. RBAC Security Flow
```mermaid
graph TD
    Login[User Login] --> Check{Valid Credentials?}
    Check -->|No| Reject[Show Error]
    Check -->|Yes| Session[Set Session State]
    Session --> RoleCheck{Role = Admin?}
    RoleCheck -->|Yes| FullAccess[Access All Pages]
    RoleCheck -->|No| PageCheck{Is Page Restricted?}
    PageCheck -->|Yes| Deny[Show Access Denied]
    PageCheck -->|No| Grant[Render Page]
```

## 5. Deployment Topology (Docker Compose)
```mermaid
graph TD
    subgraph Host / VM
        subgraph Docker Network
            StreamlitContainer[Parcl Dashboard Container\n:8501]
            FastAPIContainer[Parcl API Container\n:8000]
            VolumeLogs[(Volume: /logs)]
        end
    end
    
    Internet((Internet)) -->|HTTPS/8501| StreamlitContainer
    StreamlitContainer -->|HTTP/8000| FastAPIContainer
    StreamlitContainer --> VolumeLogs
    FastAPIContainer --> VolumeLogs
```
