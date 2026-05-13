# AI Multi-Agent Game Mod Development Platform

> 🎮 AI 驱动的游戏 Mod 开发平台 - 多智能体协作，一键生成 Mod

## 🌟 项目亮点

- **多 Agent 协作架构**：Coordinator、Model Matcher、Skeleton Retarget、Quality Checker 四大 Agent 协同工作
- **MiMo 深度集成**：调用小米 MiMo API 进行模型分析、骨骼适配建议、智能匹配
- **UE4/UE5 全链路支持**：PAK 解析 → 模型提取 → 骨骼重定向 → 质量验证 → 一键打包
- **Electron 桌面客户端**：灵动岛状态监控 + AI 桌面宠物助手
- **跨游戏兼容**：支持 It Takes Two、UE4 通用游戏 Mod 制作

## 📊 项目规模

- **总代码量**：12,000+ 行
- **核心模块**：6 个（core、agents、desktop、games、api、docs）
- **支持游戏**：It Takes Two + UE4 通用
- **AI 模型**：MiMo v2.5 Pro、Claude、DeepSeek

## 🏗️ 架构设计

```
┌─────────────────────────────────────────────────────────┐
│                   Electron Desktop Client                │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │
│  │  Dock 灵动岛 │  │  宠物助手    │  │  主控制台    │     │
│  └─────────────┘  └─────────────┘  └─────────────┘     │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│              Multi-Agent Coordinator                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │
│  │Model Matcher│  │Skeleton Adpt│  │Quality Check│     │
│  │  (MiMo AI)  │  │  (MiMo AI)  │  │  (Auto)     │     │
│  └─────────────┘  └─────────────┘  └─────────────┘     │
└─────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────┐
│                 UE4 Mod Engine Core                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │
│  │ PAK Parser  │  │Model Replacer│ │Skeleton Ret │     │
│  │  (v11)      │  │  (FBX/GLB)  │  │  (Auto)     │     │
│  └─────────────┘  └─────────────┘  └─────────────┘     │
└─────────────────────────────────────────────────────────┘
```

## 🚀 快速开始

### 环境要求

- Python 3.9+
- Node.js 18+
- Electron 28+

### 安装

```bash
# 克隆仓库
git clone https://github.com/YOUR_USERNAME/mod-ai-platform.git
cd mod-ai-platform

# 安装 Python 依赖
pip install -r requirements.txt

# 安装桌面客户端依赖
cd desktop && npm install

# 启动 API 服务
cd ../api && python server.py

# 启动桌面客户端
cd ../desktop && npm start
```

### 使用 MiMo API

```python
from agents.model_matcher import ModelMatcherAgent

matcher = ModelMatcherAgent(api_key="your_mimo_api_key")
result = matcher.analyze_model_compatibility(
    source_model="cody.fbx",
    target_model="azusa_vrm.vrm"
)
print(result.recommendation)
```

## 📁 项目结构

```
mod-ai-platform/
├── core/                    # UE4 Mod 核心引擎
│   ├── __init__.py
│   ├── pak_parser.py        # PAK 文件解析器（支持 v7-v11）
│   ├── model_replacer.py    # 模型替换引擎
│   ├── skeleton_retarget.py # 骨骼重定向系统
│   ├── asset_manager.py     # 资源管理器
│   ├── fbx_handler.py       # FBX/GLB 文件处理
│   └── vertex_matcher.py    # 顶点匹配算法
├── agents/                  # AI Agent 系统
│   ├── __init__.py
│   ├── coordinator.py       # 多 Agent 协调器
│   ├── model_matcher.py     # MiMo 驱动的模型匹配
│   ├── skeleton_adapter.py  # AI 骨骼适配建议
│   ├── quality_checker.py   # 自动质量检测
│   └── mimo_client.py       # MiMo API 客户端
├── desktop/                 # Electron 桌面客户端
│   ├── main.js              # 主进程
│   ├── package.json
│   ├── src/
│   │   ├── index.html       # 主界面
│   │   ├── dock.html        # 灵动岛状态栏
│   │   └── pet.html         # 桌面宠物助手
│   └── assets/
├── games/                   # 游戏模块
│   ├── arrow-slide/         # 箭头方块消消乐
│   └── tea-merge/           # 奶茶合成
├── api/                     # 后端 API
│   ├── server.py            # Flask/FastAPI 服务
│   ├── routes/
│   │   ├── mod_routes.py    # Mod 相关 API
│   │   ├── agent_routes.py  # Agent 相关 API
│   │   └── game_routes.py   # 游戏相关 API
│   └── models/
├── tests/                   # 测试
│   ├── test_core.py
│   ├── test_agents.py
│   └── test_api.py
├── docs/                    # 文档
│   ├── architecture.md
│   ├── api_reference.md
│   └── user_guide.md
├── requirements.txt
└── README.md
```

## 🔧 技术栈

| 模块 | 技术 | 说明 |
|------|------|------|
| 核心引擎 | Python | PAK 解析、模型处理 |
| AI Agent | Python + MiMo API | 多智能体协作 |
| 桌面客户端 | Electron + HTML/CSS/JS | 跨平台桌面应用 |
| 后端 API | FastAPI | RESTful API |
| 游戏模块 | HTML5 Canvas | 小游戏 demo |
| 测试 | pytest | 单元测试 |

## 📈 开发进度

- [x] UE4 PAK 文件解析器（支持 v7-v11）
- [x] 模型替换核心引擎
- [x] 骨骼重定向系统
- [x] MiMo API 集成
- [x] 多 Agent 协调器
- [x] Electron 桌面客户端
- [x] 灵动岛状态监控
- [x] AI 桌面宠物助手
- [ ] 完整 UI 界面
- [ ] 批量处理功能
- [ ] 更多游戏支持

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- 小米 MiMo - AI 模型支持
- Hermes Agent - 多智能体框架
- OpenClaw - Agent 协作参考
