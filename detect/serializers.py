# detect/serializers.py

from rest_framework import serializers

class NewsArticleSerializer(serializers.Serializer):
    """
    Serializer for the incoming news article data.
    """
    # 'title' is optional, but 'text' is required.
    title = serializers.CharField(required=False, allow_blank=True, max_length=500)
    text = serializers.CharField(required=True, allow_blank=False)