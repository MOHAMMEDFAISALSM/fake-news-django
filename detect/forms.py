from django import forms

class NewsForm(forms.Form):
    """
    Form for the new professional UI.
    We don't use placeholders here, as the HTML <label> handles it.
    We just make sure the widgets have the correct IDs for the labels.
    """
    title = forms.CharField(
        required=False,
        widget=forms.TextInput(attrs={
            'id': 'id_title', # This matches <label for="id_title">
        })
    )
    
    text = forms.CharField(
        required=True,
        widget=forms.Textarea(attrs={
            'id': 'id_text', # This matches <label for="id_text">
        })
    )