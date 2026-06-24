import sys
from pathlib import Path


# tests/conftest.py 的上两级目录就是项目根目录：
# paper-reading-agent/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 确保 pytest 可以导入项目根目录中的 agent 包。
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))