import sys
import json
from src.ensemble import ensemble_predict

def predict(image_path: str, use_openai: bool = True) -> dict:
    print(f"Analyzing: {image_path}")
    result = ensemble_predict(image_path, use_openai=use_openai)

    print(f"\n{'='*40}")
    print(f"  Breed      : {result['breed'].replace('_', ' ').title()}")
    print(f"  Confidence : {result['confidence']*100:.1f}%")
    print(f"  OpenAI says: {result['openai']['breed']}")
    print(f"  Reason     : {result['openai']['reason']}")
    print(f"{'='*40}")
    print("\nAll scores:")
    for breed, score in sorted(result["all_scores"].items(),
                                key=lambda x: x[1], reverse=True):
        bar = "█" * int(score * 30)
        print(f"  {breed:<20} {score:.4f}  {bar}")

    return result

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <image_path>")
        sys.exit(1)
    predict(sys.argv[1])