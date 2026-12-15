import asyncio
import logging
import os

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.types import Message
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

from anime_n3_agent.graph import graph
from anime_n3_agent.state import YukiState


load_dotenv()

logger = logging.getLogger(__name__)

dp = Dispatcher()


@dp.message(CommandStart())
async def start_handler(message: Message) -> None:
    await message.answer(
        "お兄ちゃん〜！🌸\n\n"
        "Em là Yuki, em gái đồng hành cùng anh "
        "trên hành trình chinh phục JLPT N3!\n\n"
        "Anh muốn học ngữ pháp nào hôm nay? 💕"
    )


@dp.message(F.text)
async def text_handler(message: Message) -> None:
    if not message.text:
        return

    initial_state: YukiState = {
        "messages": [HumanMessage(content=message.text)],
        "input_type": "text",
    }

    try:
        # LangGraph hiện sử dụng các node đồng bộ.
        # Chạy trong thread để không chặn event loop Telegram.
        result = await asyncio.to_thread(
            graph.invoke,
            initial_state,
        )

        answer = result.get("response_text")

        if not answer:
            await message.answer("Yuki chưa nghĩ ra câu trả lời rồi 🥺")
            return

        # Telegram giới hạn độ dài một tin nhắn.
        for start in range(0, len(answer), 4000):
            await message.answer(answer[start : start + 4000])

    except Exception:
        logger.exception("LangGraph execution failed")

        await message.answer(
            "Anh Phú ơi, Yuki gặp một chút lỗi rồi 🥺\nAnh thử nhắn lại giúp em nhé!"
        )


async def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")

    if not token:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN in .env")

    bot = Bot(token=token)

    try:
        logger.info("Starting Yuki Telegram Bot...")
        await dp.start_polling(bot)
    finally:
        await bot.session.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main())
