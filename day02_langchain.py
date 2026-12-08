from argparse import ArgumentParser
from getpass import getpass
from os import getenv
from pathlib import Path

from dotenv import dotenv_values
from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, before_model
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.language_models import BaseChatModel
from langgraph.runtime import Runtime


def get_weather(city: str) -> str:
    """返回指定城市的演示天气数据。"""
    return f"{city}：晴，2°C（演示数据）"


@before_model
def show_message_state(state: AgentState, runtime: Runtime) -> None:
    message_types = [message.type for message in state["messages"]]
    print("调用模型前的消息状态", message_types)


def create_chat_model(model_name: str | None = None, *, prompt_for_key: bool = False) -> BaseChatModel:
    if model_name is not None:
        return init_chat_model(model_name)

    local_config = dotenv_values(Path(__file__).with_name(".env"))
    api_key = getenv("DEEPSEEK_API_KEY") or local_config.get("DEEPSEEK_API_KEY")
    if not api_key and prompt_for_key:
        api_key = getpass("请输入 DeepSeek API Key：")
    if not api_key or not api_key.strip():
        raise ValueError("请在项目 .env 里配置 DEEPSEEK_API_KEY。")

    return init_chat_model(
        "openai:deepseek-flash",
        api_key=api_key.strip(),
        base_url="https://api.deepseek.com",
        extra_body={"thinking": {"type": "disabled"}},
    )


def main(model_name: str | None) -> None:
    try:
        model = create_chat_model(model_name, prompt_for_key=True)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    # 第一步，单独调用模型，观察它接收和返回什么消息。
    reply = model.invoke([HumanMessage(content="请用一句话解释 HTTP 是什么。")])
    print("模型回复", reply.text)

    # 第二步，把同一个模型和一个 Python 函数组成 Agent。
    agent = create_agent(
        model=model,
        tools=[get_weather],
        system_prompt="回答天气问题前，请先调用天气工具，再根据工具结果回答。",
        middleware=[show_message_state],
    )
    result = agent.invoke({"messages": [HumanMessage(content="上海天气怎么样？")]})

    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print("模型请求调用工具", call["name"], call["args"])
        elif isinstance(message, ToolMessage):
            print("Python 工具返回", message.content)

    print("Agent 最终回复", result["messages"][-1].text)


if __name__ == "__main__":
    parser = ArgumentParser(description="AgentGuide 第 2 天的 LangChain 练习")
    parser.add_argument("model", nargs="?", help="模型标识（provider:model）；省略时使用 DeepSeek 官方 API")
    main(parser.parse_args().model)
