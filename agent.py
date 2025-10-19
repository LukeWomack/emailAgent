import anthropic
import json
import os

# init anthropic client
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
#json tool definitions
tools = [
  {
    "name": "analyze-tone",
    "description": "Analyzes the tone of an email and provides feedback on how to better improve",
    "input_schema": {
        "type": "object",
        "properties": {
            "email_text": {
                "type": "string",
                "description": "The email text to analyze"
            }
        },
        "required": ["email_text"]
    },
  },
  {
    "name": "improve_email",
    "description": "Suggests improvements to make an email more professional/concise",
    "input_schema": {
          "type": "object",
          "properties": {
              "email_text": {
                "type": "string",
                "description": "The email text to analyze"
              },
              "goal": {
                "type": "string",
                "description": "What to optimize for: 'professional', 'friendly', 'concise', 'persuasive'" 
              }
          },
          "required": ["email_text", "goal"]
      }
  },
  {
    "name": "check_email_length",
    "description": "Checks if an email is too long and suggests what to cut out",
    "input_schema": {
          "type": "object",
          "properties": {
              "email_text": {
                "type": "string",
                "description": "The email text to analyze"
              },
          },
          "required": ["email_text"]
      }
  }
]

# tool implementation
def analyze_email_tone(email_text):
  # simulating tone analysis with basic metrics
  word_count = len(email_text.split())
  exclamation_count = email_text.count('!')
  question_count = email_text.count('?')
  
  # mocking tones for the LLM to know what would dictate particular emotions
  tone = "neutral"
  if exclamation_count > 2:
    tone = "enthusiastic"
  elif question_count > 2:
    tone = "inquisitive"
  elif any(word in email_text.lower() for word in ['please', 'kindly', 'would you']):
    tone = "polite"
  
  return {
    "tone": tone,
    "word_count": word_count,
    "analysis": f"The email has a {tone} tone with {word_count} words."
  }
  

def improve_email(email_text, goal):
  # provide suggestions
  suggestions = {
    "professional": "Consider removing casual phrases and using formal language.",
    "friendly": "Add a personal touch and a kind greeting.",
    "concise": "Remove redundant phrases and get to the point.",
    "persuasive": "Include clear benefits and a strong call to action."
  }
  return {
    "goal": goal,
    "suggestion": suggestions.get(goal, "Invalid goal specified.")
  }

def check_email_length(email_text):
  # check length in words
  word_count = len(email_text.split())
  status = "good"
  if word_count > 300:
    status = "too long"
  elif word_count < 50: 
    status = "too short"
    
  return {
    "word_count": word_count,
    "status": status,
    "recommendation": f"Email is {status}. Aim for 100-250 words for optimal readability."
  }

def process_tool_call(tool_name, tool_input):
  # route calls to appropriate func
  if tool_name == "analyze_email_tone":
    return analyze_email_tone(tool_input["email_text"])
  elif tool_name == "improve_email":
    return improve_email(tool_input["email_text"], tool_input["goal"])
  elif tool_name == "check_email_length":
    return check_email_length(tool_input["email_text"])
  else: 
    return {"error": "Unknown tool"}

# main agent loop
def run_email_agent(user_message):  
  messages = [{"role": "user", "content": user_message}]
  
  print(f"\n{'='*60}")
  print(f"USER: {user_message}")
  print(f"\n{'='*60}")
  
  while True:
    response = client.messages.create(
      model="claude-3-haiku-20240307",
      max_tokens=4096,
      tools=tools,
      messages=messages
    )
  
  # check if agent is done
    if response.stop_reason == "tool_use":
      # add agents response to messages
      messages.append({"role": "assistant", "content": response.content})
    
      # process tool calls 
      tool_results = []
      for block in response.content:
        if block.type == "tool_use":
          print(f"Using tool: {block.name}")
          print(f"Input: {json.dumps(block.input)}")

          result = process_tool_call(block.name, block.input)
          print(f"Result: {json.dumps(result)}\n")

          tool_results.append({
            "type": "tool_result",
            "tool_use_id": block.id,
            "content": json.dumps(result)
          })

      messages.append({"role": "user", "content": tool_results})
    
    elif response.stop_reason == "end_turn":
      # Print final response
      final_response = next(
        (block.text for block in response.content if hasattr(block, "text")),
        None
      )
      print(f"ASSISTANT: {final_response}\n")
      break
    else:
      break
  return response


if __name__ == "__main__":
  # example usage
  email_draft = """
  Hi Sarah,

  I wanted to follow up on our meeting last week about the Q4 project timeline. 
  I think we need to revisit the deadlines because the development team is running 
  behind schedule. Would it be possible to push the launch date back by two weeks?
  
  Let me know your thoughts when you get a chance!!!
  
  Thanks so much,
  Mike
"""

  run_email_agent(f"Use the tools available to you and analyze this email: {email_draft}")