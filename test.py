# import time

# def task():
#     time.sleep(3)
#     print("任务完成")

# task()
# task()
# task()

# import asyncio

# async def task():
#     await asyncio.sleep(3)
#     print("任务完成")

# async def main():
#     await asyncio.gather(
#         task(),
#         task(),
#         task()
#     )

# asyncio.run(main())


from fastapi import FastAPI

app = FastAPI()
import time

@app.get("/wrong")
async def wrong():
    time.sleep(10)
    return {"message": "success"}