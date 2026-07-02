import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding='utf-8')

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from services.rag_engine import RAGEngine
from services.map_tool import MapTool
from services.agent import ReceptionistAgent

def main():
    print("=" * 60)
    print("           RECEPTIONIST CLI INTERACTIVE CHAT")
    print("=" * 60)
    
    rag = RAGEngine()
    map_tool = MapTool()
    agent = ReceptionistAgent(rag_engine=rag, map_tool=map_tool)
    
    print("Scanning document directory...")
    new_chunks = rag.ingest_documents()
    if new_chunks > 0:
        print(f"Indexed {new_chunks} new chunks.")
    
    
    
    bot_lat = config.DEFAULT_BOT_LAT
    bot_lon = config.DEFAULT_BOT_LON
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit"]:
                print("Goodbye!")
                break
                
            print("\nThinking...")
            stream = agent.query_stream(user_input, bot_lat, bot_lon)
            
            print("\nReceptionist: ", end="", flush=True)
            route_meta = None
            for chunk in stream:
                if chunk["type"] == "text":
                    print(chunk["content"], end="", flush=True)
                elif chunk["type"] == "meta":
                    route_meta = chunk["route_meta"]
            print()
            
            if route_meta:
                print("\n📍 Navigation Route Summary:")
                print(f"  • Start: {route_meta['start_name']}")
                print(f"  • Destination: {route_meta['destination_name']}")
                print(f"  • Total Distance: {route_meta['distance_m']} meters")
                print(f"  • Walking Time: {round(route_meta['duration_s'] / 60, 1)} minutes")
                print("  • Path Steps:")
                for step in route_meta["steps"]:
                    print(f"    - {step['instruction']} ({step['distance_m']}m)")
                    
            print("-" * 60)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
