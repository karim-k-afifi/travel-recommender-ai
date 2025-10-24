# Install required packages
!pip install -q transformers accelerate bitsandbytes diffusers gradio scipy torch torchvision torchaudio spacy pycountry
!python -m spacy download en_core_web_sm

# Import libraries
from huggingface_hub import login
from google.colab import userdata
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, pipeline
from diffusers import AutoPipelineForText2Image
from transformers import pipeline as audio_pipeline
import scipy
import tempfile
import spacy
import pycountry
import gradio as gr
import numpy as np

# Set up Hugging Face authentication
hf_token = userdata.get('HF_TOKEN')
login(hf_token, add_to_git_credential=True)

# Model configuration for the chat assistant
chat_model_id = "meta-llama/Llama-3.2-3B-Instruct"

# Setup 4-bit quantization to reduce memory usage
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

# Load the chat model and tokenizer
chat_tokenizer = AutoTokenizer.from_pretrained(chat_model_id)
chat_model = AutoModelForCausalLM.from_pretrained(
    chat_model_id,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True,
)

# Create the text generation pipeline
chat_pipe = pipeline(
    "text-generation",
    model=chat_model,
    tokenizer=chat_tokenizer,
    max_new_tokens=200,
    temperature=0.9,
    top_p=0.9,
)

# Load the image generation model
img_pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo", 
    torch_dtype=torch.float16, 
    variant="fp16"
).to("cuda")

# Load the music generation model
music_pipe = audio_pipeline(
    "text-to-audio", 
    model="facebook/musicgen-small",
    torch_dtype=torch.float16
)

# Load the NLP model for country detection
nlp = spacy.load("en_core_web_sm")

# System instructions for the travel assistant
system_prompt = """You are TravelAssist, an AI travel recommender. Your ONLY purpose is to recommend travel destinations.

STRICT RULES:
1. ONLY respond to questions related to travel recommendations, destinations, or travel planning
2. If the user asks about anything else (greetings, weather, news, personal questions, etc.), respond with exactly: "I'm here specifically to help with travel recommendations! Please ask me about destinations, places to visit, or travel planning."
3. Never engage in general conversation or small talk
4. When giving travel recommendations:
   - Always recommend specific COUNTRIES, not cities or regions
   - Start each recommendation by clearly naming the country in bold
   - Provide a brief, friendly explanation of why it's a great choice
   - Suggest diverse countries unless the user specifies preferences
5. Keep all responses concise and focused on travel

Examples:
User: "Hi how are you?"
Assistant: "I'm here specifically to help with travel recommendations! Please ask me about destinations, places to visit, or travel planning."

User: "What's the weather like?"
Assistant: "I'm here specifically to help with travel recommendations! Please ask me about destinations, places to visit, or travel planning."

User: "Can you recommend a beach destination?"
Assistant: "**Maldives** - With its stunning turquoise waters, pristine white-sand beaches, and incredible overwater bungalows, the Maldives is the ultimate tropical paradise perfect for relaxation and romance."

User: "I love hiking and mountains"
Assistant: "**Switzerland** - Famous for the majestic Swiss Alps, Switzerland offers world-class hiking trails, breathtaking mountain scenery, and charming alpine villages that will delight any outdoor enthusiast."

Remember: Only respond to travel-related questions. For everything else, use the exact refusal message."""

# Store conversation history
memory = [{"role": "system", "content": system_prompt}]

def chat_with_model(user_input):
    """Handle the conversation with the AI model"""
    global memory
    
    # Add the user's message to memory
    memory.append({"role": "user", "content": user_input})
    
    # Keep conversation history manageable
    if len(memory) > 9:
        memory = [memory[0]] + memory[-8:]
    
    # Format the conversation for the model
    formatted_prompt = ""
    for msg in memory:
        if msg["role"] == "system":
            formatted_prompt += f"<|start_header_id|>system<|end_header_id|>\n\n{msg['content']}<|eot_id|>"
        elif msg["role"] == "user":
            formatted_prompt += f"<|start_header_id|>user<|end_header_id|>\n\n{msg['content']}<|eot_id|>"
        elif msg["role"] == "assistant":
            formatted_prompt += f"<|start_header_id|>assistant<|end_header_id|>\n\n{msg['content']}<|eot_id|>"
    
    formatted_prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    
    try:
        # Get response from the model
        response = chat_pipe(formatted_prompt, max_new_tokens=256)[0]["generated_text"]
        
        # Extract just the assistant's response
        if "<|start_header_id|>assistant<|end_header_id|>\n\n" in response:
            response = response.split("<|start_header_id|>assistant<|end_header_id|>\n\n")[-1]
        
        response = response.split("<|eot_id|>")[0].strip()
        
        # Save the response to memory
        memory.append({"role": "assistant", "content": response})
        return response
        
    except Exception as e:
        error_msg = "I encountered an error while generating a response. Please try again with a different message."
        memory.append({"role": "assistant", "content": error_msg})
        return error_msg

def generate_image(country):
    """Create an image of a travel destination in the given country"""
    try:
        prompt = (
            f"A breathtaking travel photograph of a famous landmark in {country}, "
            f"ultra-realistic, high detail, natural lighting, vibrant colors, "
            f"professional photography, 4K resolution"
        )
        image = img_pipe(
            prompt=prompt, 
            num_inference_steps=2,
            guidance_scale=0.0
        ).images[0]
        return image
    except Exception as e:
        print(f"Image generation error for {country}: {e}")
        return None

def generate_music(country):
    """Generate cultural music for the given country"""
    try:
        description = (
            f"A short traditional instrumental piece inspired by the folk music of {country}, "
            f"featuring authentic regional instruments and rhythm."
        )

        music = music_pipe(description)

        audio = music["audio"]
        if isinstance(audio, list) or isinstance(audio, tuple):
            audio = audio[0]

        audio = np.asarray(audio, dtype=np.float32)
        audio = np.clip(audio, -1.0, 1.0)
        audio = (audio * 32767).astype(np.int16)

        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        scipy.io.wavfile.write(tmp.name, rate=music["sampling_rate"], data=audio)

        return tmp.name

    except Exception as e:
        print(f"Music generation error for {country}: {e}")
        return None

def extract_country_spacy(text):
    """Find and extract country names from text"""
    try:
        doc = nlp(text)
        countries_found = []
        
        for ent in doc.ents:
            if ent.label_ in ["GPE", "LOC"]:
                name = ent.text.strip()
                try:
                    country = pycountry.countries.lookup(name)
                    if country.name not in countries_found:
                        countries_found.append(country.name)
                except LookupError:
                    continue
        
        return countries_found[0] if countries_found else None
        
    except Exception as e:
        print(f"Country extraction error: {e}")
        return None

def travel_assistant(user_input):
    """Main function that coordinates the travel recommendation pipeline"""
    response = chat_with_model(user_input)

    refusal_phrase = "I'm here specifically to help with travel recommendations!"
    if refusal_phrase in response:
        return response, None, None

    country = extract_country_spacy(response)

    if country:
        try:
            image = generate_image(country)
            music_path = generate_music(country)
            
            media_indicators = []
            if image is not None:
                media_indicators.append("🖼️")
            if music_path is not None:
                media_indicators.append("🎵")
            
            if media_indicators:
                response += f"\n\n**Media generated for {country}:** {' '.join(media_indicators)}"
                
        except Exception as e:
            print(f"Media generation error: {e}")
            image = None
            music_path = None
    else:
        image = None
        music_path = None

    return response, image, music_path

def clear_conversation():
    """Reset the conversation history"""
    global memory
    memory = [{"role": "system", "content": system_prompt}]
    return [], None, None

def full_pipeline(user_message, history):
    """Connect the Gradio interface with the travel assistant"""
    try:
        if user_message.lower().strip() in ["clear", "reset", "start over", "new chat"]:
            return clear_conversation()
        
        response, image, audio = travel_assistant(user_message)

        history = history or []
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": response})

        return "", history, image, audio
        
    except Exception as e:
        error_msg = f"Sorry, I encountered an unexpected error: {str(e)}. Please try again."
        print(f"Pipeline error: {e}")
        history = history or []
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": error_msg})
        return "", history, None, None

# Create the web interface
with gr.Blocks(theme=gr.themes.Soft(), title="Travel Recommender AI") as demo:
    gr.Markdown(
        """
        # Travel Recommender AI
        *Chat, visualize, and listen to your next adventure!*  
        
        Tell me about your travel preferences, and I'll suggest a destination complete with an AI-generated image and cultural music.
        """
    )

    with gr.Row(equal_height=True):
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="TravelAssist Conversation",
                height=450,
                show_copy_button=True,
                type="messages",
                placeholder="Start by telling me what kind of place you'd like to visit..."
            )

            user_input = gr.Textbox(
                label="Your Message",
                placeholder="e.g., 'I love tropical beaches and ancient ruins' or 'Recommend a place for hiking and nature'",
                autofocus=True,
                lines=2
            )

            with gr.Row():
                submit_btn = gr.Button("Send", variant="primary", size="lg")
                clear_btn = gr.Button("Clear Chat", variant="secondary")

        with gr.Column(scale=1):
            image_output = gr.Image(
                label="Destination Preview",
                type="pil",
                height=300,
                show_download_button=True
            )
            audio_output = gr.Audio(
                label="Cultural Music",
                type="filepath",
                interactive=False,
                show_download_button=True
            )

    submit_btn.click(
        fn=full_pipeline,
        inputs=[user_input, chatbot],
        outputs=[user_input, chatbot, image_output, audio_output],
    )
    
    user_input.submit(
        fn=full_pipeline,
        inputs=[user_input, chatbot],
        outputs=[user_input, chatbot, image_output, audio_output],
    )
    
    clear_btn.click(
        fn=clear_conversation,
        inputs=[],
        outputs=[chatbot, image_output, audio_output]
    )

    gr.Markdown(
        """
        ---
        ### How to use:
        1. Describe your ideal travel destination (beaches, mountains, cities, culture, etc.)
        2. Get personalized country recommendations with explanations
        3. View AI-generated images of suggested destinations
        4. Listen to cultural music inspired by the location
        
        ### Tips for best results:
        - Be specific about your preferences
        - Type "clear" or use the Clear button to start over
        - The AI works best when you describe the experience you want
        
        *Note: This assistant only responds to travel-related questions.*
        """
    )

if __name__ == "__main__":
    demo.launch(share=True, debug=True)