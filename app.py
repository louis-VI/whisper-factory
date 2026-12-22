import os
import uvicorn
from whisper_factory.api import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run("app:app", host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "7860")), workers=1)
