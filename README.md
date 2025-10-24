# Travel Recommender AI

An intelligent travel assistant that provides personalized country recommendations with AI-generated images and cultural music.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Models-yellow)

## Features

- **Smart Travel Recommendations**: Get personalized country suggestions based on your preferences
- **AI-Generated Images**: Visualize destinations with Stable Diffusion XL Turbo
- **Cultural Music**: Experience traditional music from recommended countries via MusicGen
- **Natural Conversations**: Chat with Llama 3.2 3B Instruct model
- **Web Interface**: User-friendly Gradio interface

## Quick Start

### Prerequisites

- Python 3.8+
- GPU with sufficient VRAM (recommended)
- Hugging Face token with access to Llama 3.2

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/travel-recommender-ai.git
   cd travel-recommender-ai
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

3. **Set up Hugging Face token**:
   - Get your token from [Hugging Face](https://huggingface.co/settings/tokens)
   - Set it as an environment variable or in Google Colab secrets as `HF_TOKEN`

### Usage

Run the application:
```bash
python travel_recommender.py
```

The Gradio interface will launch and provide a shareable link.

## How It Works

### Architecture
1. **Text Generation**: Llama 3.2 3B Instruct for intelligent travel conversations
2. **Country Detection**: SpaCy NER with pycountry for accurate country identification
3. **Image Generation**: SDXL-Turbo for fast, high-quality destination images
4. **Music Generation**: MusicGen for 30-second cultural audio experiences
5. **Memory Management**: Conversation history with context limits

### Models Used
- **Chat**: `meta-llama/Llama-3.2-3B-Instruct`
- **Images**: `stabilityai/sdxl-turbo`
- **Music**: `facebook/musicgen-small`
- **NLP**: `en_core_web_sm`

## Example Interactions

### Travel Questions:
- "Recommend a country with beautiful beaches"
- "I love hiking and mountains, where should I go?"
- "Suggest a cultural destination with ancient history"

### Non-Travel Questions:
- "Hi how are you?" → "I'm here specifically to help with travel recommendations!"
- "What's the weather like?" → "I'm here specifically to help with travel recommendations!"

## Project Structure

```
travel-recommender-ai/
├── travel_recommender.py     # Main application file
├── requirements.txt          # Python dependencies
├── README.md                # Project documentation
```

## Configuration

### Memory Settings
- Conversation history limited to 10 messages
- System prompt enforces travel-only responses
- Automatic context management

### Generation Parameters
- **Text**: Temperature 0.9, Top-p 0.9, Max tokens 256
- **Images**: 2 inference steps, Guidance scale 0.0
- **Music**: 30-second cultural instrumental pieces

## Features in Detail

### Smart Filtering
- Only responds to travel-related queries
- Provides clear guidance for off-topic questions
- Maintains conversation context for follow-ups

### Media Generation
- **Images**: Ultra-realistic destination photos
- **Music**: 30-second authentic cultural instrumental pieces
- **Fast Processing**: Optimized for quick generation

### User Experience
- Clean Gradio interface with real-time updates
- Media download options
- Conversation reset functionality
- Mobile-responsive design

## Limitations

- Requires significant GPU memory for all models
- Music generation may occasionally fail
- Country detection depends on model response quality
- Limited to country-level recommendations

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for:

- Additional travel features
- Improved model performance
- Better error handling
- Enhanced user interface

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- [Hugging Face](https://huggingface.co) for model hosting
- [Meta](https://meta.ai) for Llama 3.2
- [Stability AI](https://stability.ai) for SDXL-Turbo
- [Facebook Research](https://research.facebook.com) for MusicGen

---

**Note**: This is a demo application for educational purposes. For production use, consider implementing rate limiting, caching, and proper error handling.