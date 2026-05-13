# Mod AI Platform - Architecture Documentation

## Overview

Mod AI Platform is an AI multi-agent system for game mod development. It combines UE4 PAK parsing, model replacement, skeleton retargeting, and quality checking into a unified platform powered by MiMo AI.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Electron Desktop Client                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  Main Window  │  │  Status Dock  │  │  Pet Assistant│         │
│  │  (Controls)   │  │  (Dynamic     │  │  (Animated   │          │
│  │              │  │   Island)     │  │   Helper)    │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ IPC
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend Server                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  REST API     │  │  WebSocket   │  │  Background  │          │
│  │  Endpoints    │  │  Updates     │  │  Tasks       │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Multi-Agent Coordinator                        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  Task         │  │  Agent       │  │  Result      │          │
│  │  Decomposer   │  │  Dispatcher  │  │  Aggregator  │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│ Model Matcher │  │  Skeleton    │  │  Quality     │
│ Agent         │  │  Adapter     │  │  Checker     │
│               │  │  Agent       │  │  Agent       │
└──────────────┘  └──────────────┘  └──────────────┘
        │                     │                     │
        ▼                     ▼                     ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│  MiMo API    │  │  MiMo API    │  │  MiMo API    │
│  (Analysis)  │  │  (Mapping)   │  │  (Validation)│
└──────────────┘  └──────────────┘  └──────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Core Engine                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  PAK Parser   │  │  Model       │  │  Skeleton    │          │
│  │  (v7-v11)     │  │  Replacer    │  │  Retarget    │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │  Asset        │  │  FBX/GLB     │  │  Vertex      │          │
│  │  Manager      │  │  Handler     │  │  Matcher     │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────────────┘
```

## Module Descriptions

### 1. Core Engine (`core/`)

The core engine provides low-level functionality for game mod development.

#### PAK Parser (`pak_parser.py`)
- Parses UE4 PAK files (versions 7-11)
- Supports directory index reading
- Handles multiple compression methods (ZLIB, LZ4, Oodle)
- Provides file extraction with hash verification

#### Model Replacer (`model_replacer.py`)
- Loads FBX and GLB/GLTF models
- Analyzes model compatibility
- Performs vertex matching between models
- Transfers bone weights
- Exports modified models

#### Skeleton Retarget (`skeleton_retarget.py`)
- Maps bones between different skeletons
- Supports multiple mapping strategies:
  - Name matching
  - Hierarchy matching
  - Position matching
  - Hybrid matching
- Transfers animations across skeletons

#### Asset Manager (`asset_manager.py`)
- Scans and discovers game assets
- Tracks asset metadata
- Manages asset versions
- Provides caching

#### FBX/GLB Handler (`fbx_handler.py`)
- Reads and writes FBX files (with FBX SDK)
- Reads and writes GLB/GLTF files
- Extracts mesh, skeleton, and animation data

#### Vertex Matcher (`vertex_matcher.py`)
- Nearest neighbor vertex matching
- Normal-weighted matching
- UV-aware matching
- Region-based matching

### 2. AI Agents (`agents/`)

The agent system provides AI-powered assistance for mod development.

#### Agent Coordinator (`coordinator.py`)
- Decomposes complex tasks into subtasks
- Dispatches tasks to appropriate agents
- Manages task dependencies
- Aggregates results

#### Model Matcher Agent (`model_matcher.py`)
- Analyzes model topology
- Recommends compatible replacement pairs
- Uses MiMo API for intelligent analysis

#### Skeleton Adapter Agent (`skeleton_adapter.py`)
- Analyzes skeleton structures
- Suggests bone mappings
- Provides retargeting recommendations

#### Quality Checker Agent (`quality_checker.py`)
- Validates mod file integrity
- Checks format compatibility
- Analyzes performance impact
- Generates quality reports

#### MiMo Client (`mimo_client.py`)
- Wraps Xiaomi MiMo API
- Handles authentication
- Manages rate limiting
- Supports streaming responses

### 3. Desktop Client (`desktop/`)

The Electron-based desktop application.

#### Main Process (`main.js`)
- Window management
- IPC communication
- Status monitoring
- File operations

#### Status Dock (`dock.html`)
- Dynamic Island style status display
- Shows real-time agent status
- Click-through transparent areas

#### Pet Assistant (`pet.html`)
- Animated desktop pet
- Shows agent mood/status
- Interactive (click to pet)

### 4. API Server (`api/`)

FastAPI backend providing REST API.

#### Endpoints
- `/api/mod/analyze` - Analyze mod files
- `/api/mod/match` - Match models
- `/api/skeleton/analyze` - Analyze skeletons
- `/api/skeleton/retarget` - Retarget skeletons
- `/api/quality/check` - Quality check
- `/api/workflow/run` - Run workflows

### 5. Games (`games/`)

Demo games showcasing platform capabilities.

#### Arrow Slide (`arrow-slide/`)
- Arrow puzzle game
- Demonstrates Canvas rendering

#### Tea Merge (`tea-merge/`)
- Tea merging puzzle
- Demonstrates game logic

## Data Flow

1. **User uploads mod** → API receives file → Stores in uploads/
2. **Analysis requested** → Coordinator creates task → Model Matcher analyzes
3. **Skeleton retarget** → Skeleton Adapter maps bones → MiMo suggests improvements
4. **Quality check** → Quality Checker validates → Generates report
5. **Results returned** → Coordinator aggregates → Returns to user

## Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Core Engine | Python | PAK parsing, model processing |
| AI Agents | Python + MiMo API | Intelligent analysis |
| Desktop | Electron | Cross-platform UI |
| API | FastAPI | REST API |
| Games | HTML5 Canvas | Demo applications |
| Testing | pytest | Unit tests |

## Configuration

### Environment Variables

```bash
# MiMo API
MIMO_API_KEY=your_api_key
MIMO_BASE_URL=https://api.token-plan-cn.xiaomimimo.com/v1

# Hermes Integration
HERMES_HOME=~/.hermes

# API Server
API_HOST=0.0.0.0
API_PORT=8000
```

### Config File

Located at `~/.config/mod-ai-platform/config.json`:

```json
{
  "mimo_api_key": "your_key",
  "output_dir": "~/mod-output",
  "enable_dock": true,
  "enable_pet": true
}
```

## Security Considerations

1. **API Keys**: Store in environment variables, not code
2. **File Uploads**: Validate file types and sizes
3. **CORS**: Configure allowed origins in production
4. **Rate Limiting**: Implement for API endpoints

## Performance Optimization

1. **Caching**: Cache model analysis results
2. **Async**: Use async/await for I/O operations
3. **Batching**: Batch multiple operations
4. **Streaming**: Stream large file processing

## Future Enhancements

1. **More Games**: Support for more UE4 games
2. **AI Training**: Train custom models for better matching
3. **Plugin System**: Allow third-party plugins
4. **Cloud Processing**: Offload heavy tasks to cloud
