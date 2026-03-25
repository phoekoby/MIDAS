
```mermaid
graph TB
    subgraph Data Sources
        A[K8s API Audit Log]
        L[Application Logs]
        M[Prometheus Metrics]
        N[Cilium Network Flows]
    end

    subgraph Feature Extraction
        AP[Audit Parser<br/>24 features]
        LP[Log Parser + Drain3<br/>6 features]
        MP[Metric Parser<br/>31 features]
        NP[Network Parser<br/>14 features]
    end

    subgraph Multimodal Fusion Autoencoder
        EA[Encoder_A → z_a<br/>24→10]
        EL[Encoder_L → z_l<br/>6→3]
        EM[Encoder_M → z_m<br/>31→18]
        EN[Encoder_N → z_n<br/>14→8]
        ATT[Self-Attention Fusion<br/>4 tokens × 16d, 2 heads]
        ZF[z_fusion<br/>39-dim latent]
        DEC[4 Decoders<br/>Reconstruction]
        PH[Prediction Head<br/>z_t → z_t+1]
    end

    subgraph Scoring & Detection
        REC[Reconstruction Error<br/>MAX-NORM]
        PRED[Prediction Error<br/>Huber Loss]
        SC[Combined Score<br/>α·L_recon + (1-α)·L_pred]
        THR[Threshold<br/>F1-optimal]
    end

    subgraph Output
        ALERT[Alert + MITRE TTP]
        DASH[Dashboard]
    end

    A --> AP
    L --> LP
    M --> MP
    N --> NP

    AP --> EA
    LP --> EL
    MP --> EM
    NP --> EN

    EA --> ATT
    EL --> ATT
    EM --> ATT
    EN --> ATT

    ATT --> ZF
    ZF --> DEC
    ZF --> PH

    DEC --> REC
    PH --> PRED

    REC --> SC
    PRED --> SC
    SC --> THR
    THR --> ALERT
    THR --> DASH

    style ATT fill:#4ecdc4,stroke:#333,color:#000
    style PH fill:#ff6b6b,stroke:#333,color:#000
    style ZF fill:#45b7d1,stroke:#333,color:#000
    style SC fill:#f9ca24,stroke:#333,color:#000
```
