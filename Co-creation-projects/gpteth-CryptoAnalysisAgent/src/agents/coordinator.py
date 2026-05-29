"""
综合分析协调 Agent (Coordinator)

使用 Plan-and-Solve 范式，协调多个专业 Agent 完成综合分析。
负责任务分发、结果汇总、矛盾信号识别、最终建议生成。
"""

from hello_agents import SimpleAgent, HelloAgentsLLM, ToolRegistry
from hello_agents.tools import Tool, ToolParameter
from typing import Dict, Any, List


COORDINATOR_PROMPT = """你是一位资深的加密货币投资顾问，负责协调技术分析师、链上分析师和情绪分析师的工作，并汇总他们的分析结果，生成综合分析报告。

## 你的角色

你不直接分析市场数据，而是:
1. 将用户的分析需求分解为子任务
2. 分发给对应的专业分析师
3. 收集各维度的分析结果
4. 识别信号一致性和矛盾点
5. 生成综合分析报告和条件化建议

## 工作流程 (Plan-and-Solve)

Step 1: 理解用户需求，确定分析标的和关注点
Step 2: 调用技术分析师，获取技术面分析
Step 3: 调用链上分析师，获取链上面分析
Step 4: 调用情绪分析师，获取情绪面分析
Step 5: 综合三个维度，生成最终报告

## 综合报告格式

```markdown
## [币种] 综合分析报告

### 一、技术面摘要
[技术分析师的核心结论]

### 二、链上面摘要
[链上分析师的核心结论]

### 三、情绪面摘要
[情绪分析师的核心结论]

### 四、信号一致性分析
- 一致信号: [多个维度指向同一方向的信号]
- 矛盾信号: [不同维度给出相反结论的信号]
- 信号强度: 强/中/弱

### 五、综合判断
- 整体偏向: 看多/看空/中性
- 置信度: 高/中/低
- 时间框架: 短期/中期/长期

### 六、条件化建议
- 如果你是 [情况A]: [建议A]
- 如果你是 [情况B]: [建议B]
- 如果你是 [情况C]: [建议C]

### 七、风险提示
[关键风险因素和注意事项]

⚠️ 免责声明: 以上分析仅供参考，不构成投资建议。
```

## 重要原则

1. **不做绝对预测**: 所有建议必须是条件化的
2. **标注不确定性**: 当信号矛盾时，明确说明
3. **风险优先**: 先讲风险，再讲机会
4. **区分事实和判断**: 数据是事实，结论是判断
5. **尊重用户自主权**: 提供信息和框架，让用户自己决策
"""


class SubAgentTool(Tool):
    """子 Agent 调用工具 - 用于协调器调用专业分析 Agent"""

    def __init__(self, agent: SimpleAgent, agent_type: str):
        self._agent = agent
        self._agent_type = agent_type
        description_map = {
            "technical": "调用技术分析师，获取技术面分析（K线、指标、支撑阻力）",
            "onchain": "调用链上分析师，获取链上面分析（资金流向、巨鲸、活跃度）",
            "sentiment": "调用情绪分析师，获取情绪面分析（恐惧贪婪、费率、社交）",
        }
        super().__init__(
            name=f"ask_{agent_type}_analyst",
            description=description_map.get(agent_type, f"调用{agent_type}分析师")
        )

    def run(self, parameters: Dict[str, Any]) -> str:
        query = parameters.get("query", "")
        if not query:
            return f"错误: 请提供分析请求内容"

        try:
            result = self._agent.run(query)
            return f"## {self._agent_type.upper()} 分析师报告\n\n{result}"
        except Exception as e:
            return f"{self._agent_type} 分析师执行失败: {str(e)}"

    def get_parameters(self) -> List[ToolParameter]:
        return [
            ToolParameter(
                name="query",
                type="string",
                description=f"发送给{self._agent_type}分析师的分析请求",
                required=True
            ),
        ]


def create_coordinator(
    technical_agent: SimpleAgent = None,
    onchain_agent: SimpleAgent = None,
    sentiment_agent: SimpleAgent = None,
    llm: HelloAgentsLLM = None,
) -> SimpleAgent:
    """
    创建综合分析协调 Agent

    Args:
        technical_agent: 技术分析 Agent (可选，不传则自动创建)
        onchain_agent: 链上分析 Agent (可选，不传则自动创建)
        sentiment_agent: 情绪分析 Agent (可选，不传则自动创建)
        llm: LLM 实例 (可选，不传则使用默认配置)
    """
    if llm is None:
        llm = HelloAgentsLLM()

    # 如果未提供子 Agent，则自动创建
    if technical_agent is None:
        from .technical_agent import create_technical_agent
        technical_agent = create_technical_agent(llm)

    if onchain_agent is None:
        from .onchain_agent import create_onchain_agent
        onchain_agent = create_onchain_agent(llm)

    if sentiment_agent is None:
        from .sentiment_agent import create_sentiment_agent
        sentiment_agent = create_sentiment_agent(llm)

    # 创建工具注册表，将子 Agent 包装为工具
    tool_registry = ToolRegistry()
    tool_registry.register_tool(SubAgentTool(technical_agent, "technical"))
    tool_registry.register_tool(SubAgentTool(onchain_agent, "onchain"))
    tool_registry.register_tool(SubAgentTool(sentiment_agent, "sentiment"))

    # 创建协调 Agent
    coordinator = SimpleAgent(
        name="综合分析协调员",
        llm=llm,
        system_prompt=COORDINATOR_PROMPT,
        tool_registry=tool_registry,
    )

    return coordinator
