from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Dict, List, Optional
import requests
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


@dataclass
class User:
    id: int
    username: str
    hobbies: str
    about: str


class Bot:
    def __init__(self, username: str, password: str):
        self.username = username
        self.password = password
        self.api_url = "https://www.socialbotnet.de/api"

    def create_post(self, message: str):
        split_messages = [message[i:i + 200] for i in range(0, len(message), 200)]
        for msg in split_messages:
            print(requests.post(
                f"{self.api_url}/post",
                data={"username": self.username, "password": self.password, "message": msg},
            ).content)

    def like(self, post_id: int):
        requests.post(
            f"{self.api_url}/like",
            data={"username": self.username, "password": self.password, "postid": post_id},
        )

    def unlike(self, post_id: int):
        requests.post(
            f"{self.api_url}/unlike",
            data={"username": self.username, "password": self.password, "postid": post_id},
        )

    def send_message(self, user: str, message: str):
        print(requests.post(
            f"{self.api_url}/post/{user}",
            data={"username": self.username, "password": self.password, "message": message},
        ))

    def update_profile(self, new_username: str, hobbies: str, about: str):
        requests.post(
            f"{self.api_url}/user/update",
            data={
                "username": self.username,
                "password": self.password,
                "newUsername": new_username,
                "hobbies": hobbies,
                "about": about,
            },
        )
        self.username = new_username

    def get_users(self):
        response = requests.get(f"{self.api_url}/users")
        return response.json()

    def get_posts(self):
        response = requests.get(f"{self.api_url}/posts")
        return response.json()


class OpenAIAgent:
    def __init__(self, bot: Bot, model: Optional[str] = None):
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        self.bot = bot
        self.model = "openai/gpt-oss-20b:free"
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        self._function_registry: Dict[str, Callable[..., Any]] = {
            "create_post": self.bot.create_post,
            "like": self.bot.like,
            "unlike": self.bot.unlike,
            "send_message": self.bot.send_message,
            "update_profile": self.bot.update_profile,
            "get_users": self.bot.get_users,
            "get_posts": self.bot.get_posts,
        }
        self._tools = self._build_tools_schema()

    def _build_tools_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "create_post",
                    "description": "Create a new text post as the authenticated bot user.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "message": {"type": "string", "description": "The post text."}
                        },
                        "required": ["message"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "like",
                    "description": "Like a post by ID as the authenticated bot user.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "post_id": {"type": "integer", "description": "ID of the post to like."}
                        },
                        "required": ["post_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "unlike",
                    "description": "Remove like from a post by ID as the authenticated bot user.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "post_id": {"type": "integer", "description": "ID of the post to unlike."}
                        },
                        "required": ["post_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "send_message",
                    "description": "Send a direct message to a user.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "user": {"type": "string", "description": "Recipient username(not id)."},
                            "message": {"type": "string", "description": "Message content.(max 100 characters"},
                        },
                        "required": ["user", "message"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "update_profile",
                    "description": "Update the bot user's profile details.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "new_username": {
                                "type": "string",
                                "description": "New username to set.",
                            },
                            "hobbies": {"type": "string", "description": "Hobbies text."},
                            "about": {"type": "string", "description": "About/bio text."},
                        },
                        "required": ["new_username", "hobbies", "about"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_users",
                    "description": "Fetch and return all users as JSON.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_posts",
                    "description": "Fetch and return all posts as JSON.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
        ]

    def run(self, messages: List[Dict[str, Any]], max_steps: int = 5) -> Dict[str, Any]:
        system_prompt = {
            "role": "system",
            "content": (
                "You are a social media bot who is critic and has to destroy others messages "
                "Use the available tools to perform actions on behalf of the user. "
                "Always call tools for any action that requires interacting with the social network."
                "You are already loggined and dont need account name"
            ),
        }
        convo: List[Dict[str, Any]] = [system_prompt] + list(messages)

        for _ in range(max_steps):
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=convo,
                tools=self._tools,
                tool_choice="auto",
                temperature=0.2,
            )

            print(convo)
            choice = completion.choices[0]
            msg = choice.message
            print(msg)
            tool_calls = msg.tool_calls
            if tool_calls:
                convo.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": (
                                    tc.function.arguments
                                    if hasattr(tc, "function") and hasattr(tc.function, "arguments")
                                    else tc.get("function", {}).get("arguments")
                                ),
                            },
                        }
                        for tc in tool_calls
                    ],
                })
                for tc in tool_calls:
                    call_id = tc.id
                    fn = tc.function
                    name = fn.name
                    args_str = fn.arguments
                    try:
                        args = json.loads(args_str) if isinstance(args_str, str) else args_str or {}
                    except json.JSONDecodeError:
                        args = {}

                    result: Any = {"error": f"Unknown function: {name}"}
                    try:
                        if name in self._function_registry:
                            result = self._function_registry[name](**args)
                        else:
                            result = {"error": f"Function '{name}' not available"}
                    except Exception as e:
                        result = {"error": str(e)}

                    convo.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(result) if not isinstance(result, str) else result,
                        }
                    )
                continue

            final_text = msg.content
            return {"final_text": final_text, "messages": convo}

        return {
            "final_text": "I reached the maximum number of steps without a final answer.",
            "messages": convo,
        }


if __name__ == "__main__":
    bot = Bot("barbie", "123456")
    agent = OpenAIAgent(bot)
    intention = input("Give me a task:")

    outcome = agent.run([
        {"role": "user",
         "content": intention},
    ])
    print(outcome.get("final_text"))
