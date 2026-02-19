# 🎯 MMGraphRAG Full Pipeline Visualization

> Runtime update (2026-02-18): production pipeline now supports paper-style ingestion/query cutover for creative-domain inputs (`video/image`) with `legacy|dual|paper` routing.

## 📥 INGESTION PIPELINE (Загрузка креатива)

```mermaid
flowchart TB
    subgraph INPUT["📁 INPUT"]
        VIDEO["🎬 Video/Image"]
    end

    subgraph EXTRACTION["🔍 EXTRACTION PHASE"]
        direction TB
        
        subgraph VISUAL["👁️ Visual Analysis"]
            KF["📸 Keyframe Extraction<br/>(4 frames)"]
            SG["🖼️ Scene Graph Extraction<br/>Gemini Vision"]
        end
        
        subgraph TEXT["📝 Text Analysis"]
            TK["💬 Text Knowledge Extraction<br/>Hooks, Claims, CTAs"]
        end
        
        VIDEO --> KF
        KF --> SG
        KF --> TK
    end

    subgraph SCENE_GRAPH["🌐 SCENE GRAPH NODES"]
        SN1["👤 Person<br/>age, gender, expression"]
        SN2["📦 Object<br/>brand, color, size"]
        SN3["✏️ Text Overlay<br/>content, position"]
        SN4["🎨 Background<br/>style, colors"]
    end

    subgraph TEXT_GRAPH["📊 TEXT KNOWLEDGE NODES"]
        TN1["🎣 Hook<br/>type, persuasion"]
        TN2["📢 Claim<br/>sentiment, technique"]
        TN3["🔘 CTA<br/>urgency, text"]
        TN4["💭 Testimonial<br/>source, sentiment"]
    end

    SG --> SN1 & SN2 & SN3 & SN4
    TK --> TN1 & TN2 & TN3 & TN4

    subgraph CROSS_MODAL["🔗 CROSS-MODAL LINKING"]
        EMB["🧮 Generate Embeddings<br/>Scene + Text nodes"]
        SIM["📐 Build Similarity Matrix"]
        SPEC["🎯 Spectral Clustering"]
        LINKS["✨ Extract Links<br/>ILLUSTRATES, REINFORCES"]
        VAL["🔍 LLM Validation<br/>(low confidence only)"]
        
        EMB --> SIM --> SPEC --> LINKS --> VAL
    end

    SN1 & SN2 & SN3 & SN4 --> EMB
    TN1 & TN2 & TN3 & TN4 --> EMB

    subgraph NEO4J["🗄️ NEO4J STORAGE"]
        CREATIVE["📄 Creative Node"]
        SCENE_N["🖼️ SceneNodes"]
        TEXT_N["📝 TextNodes"]
        CROSS_L["🔗 CrossModal Links"]
        
        CREATIVE --> SCENE_N
        CREATIVE --> TEXT_N
        SCENE_N -.->|CROSS_MODAL| TEXT_N
    end

    VAL --> CREATIVE

    subgraph COMMUNITY["👥 COMMUNITY PROCESSING"]
        direction TB
        CD["🔬 Community Detection<br/>Louvain Algorithm"]
        HIER["📊 Build Hierarchy<br/>Level 0, 1, 2"]
        SUMM["📝 Summarize Communities<br/>Gemini LLM"]
        CACHE["💾 Cache Summaries"]
        
        CD --> HIER --> SUMM --> CACHE
    end

    NEO4J --> CD

    subgraph QDRANT["🔷 QDRANT VECTOR DB"]
        EMBED_S["🧮 Embed Summaries"]
        STORE["💾 Store Vectors"]
        
        EMBED_S --> STORE
    end

    CACHE --> EMBED_S

    style INPUT fill:#e1f5fe
    style EXTRACTION fill:#fff3e0
    style SCENE_GRAPH fill:#e8f5e9
    style TEXT_GRAPH fill:#fce4ec
    style CROSS_MODAL fill:#f3e5f5
    style NEO4J fill:#e3f2fd
    style COMMUNITY fill:#fff8e1
    style QDRANT fill:#efebe9
```

---

## 🔍 QUERY PIPELINE (Ответ на вопрос)

```mermaid
flowchart TB
    subgraph INPUT["❓ USER QUESTION"]
        Q["'Какие хуки лучше работают<br/>для косметики?'"]
    end

    subgraph ANALYSIS["🧠 QUESTION ANALYSIS"]
        QA["📋 Question Analyzer"]
        INTENT["🎯 Intent: COMPARE"]
        ENTITIES["🏷️ Entities: хуки, косметика"]
        SCOPE["🌍 Scope: GLOBAL"]
        
        QA --> INTENT & ENTITIES & SCOPE
    end

    Q --> QA

    subgraph REWRITE["✏️ QUERY REWRITING"]
        QR["🔄 Query Rewriter"]
        SUB1["Q1: Какие хуки использует косметика?"]
        SUB2["Q2: Какова эффективность хуков?"]
        NORM["📚 Normalize to Schema<br/>хуки → HOOK_TYPE"]
        
        QR --> SUB1 & SUB2
        QR --> NORM
    end

    SCOPE --> QR

    subgraph HYBRID["🔀 HYBRID SEARCH"]
        CLASS["🏷️ Classify Question"]
        
        subgraph GLOBAL["🌐 GLOBAL SEARCH"]
            QDRANT_S["🔷 Qdrant Search"]
            COMM_M["📊 Match Communities"]
            SUMM_R["📝 Get Summaries"]
        end
        
        subgraph LOCAL["📍 LOCAL SEARCH"]
            CYPHER["⚡ Cypher Query"]
            NEO4J_S["🗄️ Neo4j Traverse"]
            NODES["📦 Get Nodes"]
        end
        
        MERGE["🔗 Merge Results"]
        
        CLASS --> GLOBAL & LOCAL
        QDRANT_S --> COMM_M --> SUMM_R
        CYPHER --> NEO4J_S --> NODES
        SUMM_R & NODES --> MERGE
    end

    NORM --> CLASS

    subgraph PATH["🛤️ PATH REASONING"]
        PR["🔍 Path Retriever<br/>up to 5 hops"]
        PATHS["📊 Found Paths:<br/>Hook→EVOKES→Emotion→CTA"]
        RANK["⭐ Path Ranker<br/>Score by relevance"]
        TOP["🏆 Top 10 Paths"]
        INTERP["💡 Path Interpreter<br/>→ Human insights"]
        
        PR --> PATHS --> RANK --> TOP --> INTERP
    end

    MERGE --> PR

    subgraph CONTEXT["📦 CONTEXT AGGREGATION"]
        AGG["🔗 Context Aggregator"]
        GLOB_C["🌍 Global Context<br/>(community summaries)"]
        LOC_C["📍 Local Context<br/>(specific nodes)"]
        PATH_C["🛤️ Path Insights"]
        DEDUP["🧹 Deduplicate"]
        FORMAT["📄 Format for LLM"]
        
        AGG --> GLOB_C & LOC_C & PATH_C
        GLOB_C & LOC_C & PATH_C --> DEDUP --> FORMAT
    end

    INTERP --> AGG
    MERGE --> AGG

    subgraph ANSWER["💬 ANSWER GENERATION"]
        GEN["🤖 Grounded Generator"]
        STRICT["⚠️ ONLY use provided data"]
        CITE["📎 Add Citations<br/>[Source: community_5]"]
        CONF["📊 Confidence: 0.87"]
        IDK["❓ 'I don't know' if no data"]
        FINAL["✅ Final Answer"]
        
        GEN --> STRICT --> CITE --> CONF
        GEN --> IDK
        CITE & IDK --> FINAL
    end

    FORMAT --> GEN

    subgraph TRACE["📈 TRACING & OBSERVABILITY"]
        TR["🔍 Query Tracer"]
        STEP["📝 Log Each Step"]
        TIME["⏱️ Timing Info"]
        DEBUG["🐛 Debug Data"]
    end

    Q -.-> TR
    FINAL -.-> TR
    TR --> STEP & TIME & DEBUG

    subgraph OUTPUT["📤 RESPONSE"]
        ANS["💬 Answer with Citations"]
        REASON["🧠 Reasoning Path"]
        METRICS["📊 Metrics"]
    end

    FINAL --> ANS
    INTERP --> REASON
    DEBUG --> METRICS

    style INPUT fill:#e1f5fe
    style ANALYSIS fill:#fff3e0
    style REWRITE fill:#e8f5e9
    style HYBRID fill:#f3e5f5
    style PATH fill:#fce4ec
    style CONTEXT fill:#e3f2fd
    style ANSWER fill:#c8e6c9
    style TRACE fill:#fff8e1
    style OUTPUT fill:#dcedc8
```

---

## 🔄 INCREMENTAL UPDATE PIPELINE

```mermaid
flowchart LR
    subgraph TRIGGER["🔔 TRIGGER"]
        NEW["📄 New Creative Added"]
    end

    subgraph DETECT["🔍 DETECTION"]
        FIND["🔎 Find Affected<br/>Communities"]
        LIST["📋 Community IDs"]
    end

    subgraph UPDATE["🔄 UPDATE"]
        RESUM["📝 Re-summarize<br/>Affected Only"]
        REEMB["🧮 Re-embed<br/>Changed Summaries"]
        CACHE_I["🗑️ Invalidate Cache"]
    end

    subgraph RESULT["✅ RESULT"]
        FRESH["🆕 Fresh Data"]
        FAST["⚡ Fast Update"]
    end

    NEW --> FIND --> LIST --> RESUM --> REEMB --> CACHE_I --> FRESH & FAST

    style TRIGGER fill:#ffcdd2
    style DETECT fill:#fff9c4
    style UPDATE fill:#c8e6c9
    style RESULT fill:#b3e5fc
```

---

## 📊 COMPLETE SYSTEM ARCHITECTURE

```mermaid
flowchart TB
    subgraph CLIENTS["👥 CLIENTS"]
        API["🌐 REST API"]
        UI["💻 UI Dashboard"]
    end

    subgraph SERVICES["⚙️ SERVICES"]
        direction TB
        
        subgraph INGESTION["📥 Ingestion"]
            VA["Vision Analyzer"]
            GB["Graph Builder"]
            CML["Cross-Modal Linker"]
        end
        
        subgraph COMMUNITY_S["👥 Community"]
            CD["Community Detector"]
            CS["Community Summarizer"]
        end
        
        subgraph SEARCH_S["🔍 Search"]
            GS["Global Search"]
            HS["Hybrid Search"]
        end
        
        subgraph REASONING["🧠 Reasoning"]
            PR["Path Retriever"]
            PRK["Path Ranker"]
            PI["Path Interpreter"]
        end
        
        subgraph QUERY_S["❓ Query"]
            QA["Question Analyzer"]
            QR["Query Rewriter"]
        end
        
        subgraph ANSWER_S["💬 Answer"]
            CA["Context Aggregator"]
            AG["Answer Generator"]
        end
        
        subgraph OPS["📊 Operations"]
            IU["Incremental Updater"]
            QT["Query Tracer"]
            CACHE_S["Cache Service"]
        end
    end

    subgraph STORAGE["💾 STORAGE"]
        NEO4J_DB[("🗄️ Neo4j<br/>Knowledge Graph")]
        QDRANT_DB[("🔷 Qdrant<br/>Vector Search")]
        REDIS_DB[("🔴 Redis<br/>Cache")]
        GCS[("☁️ GCS<br/>Files")]
    end

    subgraph EXTERNAL["🌐 EXTERNAL"]
        GEMINI["🤖 Gemini API"]
    end

    CLIENTS --> SERVICES
    SERVICES --> STORAGE
    SERVICES --> EXTERNAL

    VA & GB & CML --> NEO4J_DB
    CD & CS --> NEO4J_DB
    GS --> QDRANT_DB
    CACHE_S --> REDIS_DB
    VA --> GCS
    VA & CS & AG --> GEMINI

    style CLIENTS fill:#e3f2fd
    style SERVICES fill:#fff8e1
    style STORAGE fill:#e8f5e9
    style EXTERNAL fill:#fce4ec
```

---

## 🔢 DATA FLOW SUMMARY

```mermaid
sequenceDiagram
    participant U as 👤 User
    participant API as 🌐 API
    participant QA as 🧠 Question Analyzer
    participant HS as 🔀 Hybrid Search
    participant PR as 🛤️ Path Retriever
    participant CA as 📦 Context Aggregator
    participant AG as 💬 Answer Generator
    participant NEO as 🗄️ Neo4j
    participant QD as 🔷 Qdrant

    U->>API: "Какие хуки работают?"
    API->>QA: Analyze question
    QA-->>API: Intent: COMPARE, Scope: GLOBAL
    
    API->>HS: Search(question)
    
    par Global Search
        HS->>QD: Semantic search
        QD-->>HS: Top 5 communities
    and Local Search
        HS->>NEO: Cypher query
        NEO-->>HS: Matching nodes
    end
    
    HS-->>API: Merged results
    
    API->>PR: Find reasoning paths
    PR->>NEO: Multi-hop traversal
    NEO-->>PR: Paths (up to 5 hops)
    PR-->>API: Ranked paths + insights
    
    API->>CA: Aggregate context
    CA-->>API: Formatted context
    
    API->>AG: Generate answer
    AG-->>API: Grounded answer + citations
    
    API-->>U: Answer + Confidence + Sources
```

---

## 📋 Legend

| Symbol | Meaning |
|--------|---------|
| 🎬 | Video/Image input |
| 🧮 | Embedding generation |
| 🔷 | Qdrant vector DB |
| 🗄️ | Neo4j graph DB |
| 🔴 | Redis cache |
| 🤖 | LLM (Gemini) |
| 🛤️ | Path/reasoning |
| 🌐 | Global (community level) |
| 📍 | Local (node level) |
| ⚡ | Fast/optimized |
| 📎 | Citation/source |

