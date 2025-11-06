from django.shortcuts import render, redirect # <-- 1. Make sure 'redirect' is imported
from .forms import NewsForm
from .ml.predict import predict_one

# --- API Imports ---
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import NewsArticleSerializer


# ===== 2. This is your NEW 'home' view =====
def home(req):
    
    # Start with an empty context
    ctx = {}

    # Check if there are results "flashed" in the session from a previous POST
    if 'result' in req.session:
        # Load the results from the session into the context
        ctx['res'] = req.session.pop('result')
        ctx['prob'] = req.session.pop('prob')
        ctx['tit'] = req.session.pop('tit')
        ctx['txt'] = req.session.pop('txt')
        
        # We re-create the form with the old data just to display it
        ctx['form'] = NewsForm({'title': ctx['tit'], 'text': ctx['txt']})
    else:
        # No session data, it's a normal GET. Show an empty form.
        ctx['form'] = NewsForm()
        ctx['res'] = None

    # Handle the POST request
    if req.method == 'POST':
        f = NewsForm(req.POST)
        if f.is_valid():
            tit = f.cleaned_data['title']
            txt = f.cleaned_data['text']
            
            # Run prediction
            pred, proba = predict_one(tit, txt)
            
            # Store results in the session
            req.session['result'] = "REAL" if pred == 1 else "FAKE"
            req.session['prob'] = round(proba * 100, 2)
            req.session['tit'] = tit
            req.session['txt'] = txt
            
            # Redirect back to the SAME view (this is the "R" in PRG)
            # This is the line that fixes the popup!
            return redirect('home')
        else:
            # If form is invalid, re-render with errors (no redirect)
            ctx['form'] = f
            return render(req, 'detect/index.html', ctx)

    # This is the GET request (either new or redirected)
    return render(req, 'detect/index.html', ctx)


# ===== 3. This is your API view (no changes) =====
class PredictAPIView(APIView):
    """
    A RESTful API endpoint for predicting fake news.
    Accepts POST requests with JSON data.
    """
    def post(self, request, *args, **kwargs):
        serializer = NewsArticleSerializer(data=request.data)
        
        if serializer.is_valid():
            title = serializer.validated_data.get('title', '')
            text = serializer.validated_data['text']
            
            try:
                pred, proba = predict_one(title, text)
                
                result_label = "REAL" if pred == 1 else "FAKE"
                confidence_real = round(proba * 100, 2)
                
                response_data = {
                    'status': 'success',
                    'prediction': result_label,
                    'confidence_real_percent': confidence_real
                }
                return Response(response_data, status=status.HTTP_200_OK)

            except Exception as e:
                return Response(
                    {'status': 'error', 'message': f'Prediction error: {str(e)}'},
                    status=status.HTTP_500_INTERNAL_SERVER_ERROR
                )
        
        else:
            return Response(
                {'status': 'error', 'message': serializer.errors},
                status=status.HTTP_400_BAD_REQUEST
            )