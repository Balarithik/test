from django.http import HttpResponse
from django.shortcuts import render
from llm.llm import LLM

# Create your views here.
def home(request):
    if request.method == 'POST':
        llm = LLM()
        result = llm.generate_text(
            prompt=request.POST.get('message'),
            max_new_tokens=64,
            num_return_sequences=1,
        )
    else:
        result = [{"generated_text": "HI, How can I help you?"}]
    return render(request, 'index.html', {'result': result[0]['generated_text']})