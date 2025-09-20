"""
AI-Enhanced Segment Namer Module
Generates intelligent, marketing-friendly segment names using LLM APIs.
"""

import pandas as pd
import numpy as np
import json
import requests
from typing import Dict, List, Any, Optional, Tuple
import time
import hashlib

from ..core.config import Config
from ..core.logging_config import get_logger


class AISegmentNamer:
    """AI-powered segment naming and description generation."""

    def __init__(self, config: Config):
        """
        Initialize AI segment namer.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Load AI configurations
        self.ai_config = config.ai_config if hasattr(config, 'ai_config') else {}
        self.api_provider = self.ai_config.get('provider', 'openai')
        self.api_key = self.ai_config.get('api_key', None)
        self.model_name = self.ai_config.get('model', 'gpt-3.5-turbo')

        # Naming templates and patterns
        self.naming_patterns = {
            'value_based': [
                'High-Value {behavior}',
                'Premium {behavior}',
                'Elite {behavior}',
                'Budget-Conscious {behavior}',
                'Value-Seeking {behavior}'
            ],
            'engagement_based': [
                'Highly Engaged {segment_type}',
                'Active {segment_type}',
                'Passive {segment_type}',
                'Dormant {segment_type}',
                'Re-engagement Candidates'
            ],
            'behavioral': [
                'Frequent {action}',
                'Occasional {action}',
                'First-Time {action}',
                'Returning {action}',
                'Loyal {action}'
            ]
        }

        # Cache for generated names to avoid redundant API calls
        self.name_cache = {}

    def generate_segment_names(self, segments: List[Dict[str, Any]],
                             use_ai: bool = True,
                             naming_style: str = 'marketing_friendly') -> Dict[str, Any]:
        """
        Generate intelligent names for segments.

        Args:
            segments: List of segment dictionaries with rules and metadata
            use_ai: Whether to use AI for name generation
            naming_style: Style of naming ('marketing_friendly', 'descriptive', 'technical')

        Returns:
            Dictionary containing generated names and metadata
        """
        self.logger.logger.info(f"Generating names for {len(segments)} segments using AI: {use_ai}")

        naming_results = {
            'segment_names': {},
            'naming_rationale': {},
            'alternative_names': {},
            'naming_confidence': {},
            'style_applied': naming_style,
            'ai_enabled': use_ai
        }

        for i, segment in enumerate(segments):
            segment_id = segment.get('name', f'Segment_{i+1}')

            if use_ai and self.api_key:
                # Use AI for intelligent naming
                ai_result = self._generate_ai_name(segment, naming_style)
                naming_results['segment_names'][segment_id] = ai_result['primary_name']
                naming_results['naming_rationale'][segment_id] = ai_result['rationale']
                naming_results['alternative_names'][segment_id] = ai_result['alternatives']
                naming_results['naming_confidence'][segment_id] = ai_result['confidence']
            else:
                # Use rule-based naming
                rule_result = self._generate_rule_based_name(segment, naming_style)
                naming_results['segment_names'][segment_id] = rule_result['primary_name']
                naming_results['naming_rationale'][segment_id] = rule_result['rationale']
                naming_results['alternative_names'][segment_id] = rule_result['alternatives']
                naming_results['naming_confidence'][segment_id] = rule_result['confidence']

        return naming_results

    def generate_segment_descriptions(self, segments_with_scores: List[Dict[str, Any]],
                                    use_ai: bool = True) -> Dict[str, str]:
        """
        Generate detailed descriptions for segments including scores and recommendations.

        Args:
            segments_with_scores: List of segments with scoring data
            use_ai: Whether to use AI for description generation

        Returns:
            Dictionary mapping segment names to descriptions
        """
        self.logger.logger.info(f"Generating descriptions for {len(segments_with_scores)} segments")

        descriptions = {}

        for segment in segments_with_scores:
            segment_name = segment.get('name', 'Unknown Segment')

            if use_ai and self.api_key:
                description = self._generate_ai_description(segment)
            else:
                description = self._generate_rule_based_description(segment)

            descriptions[segment_name] = description

        return descriptions

    def _generate_ai_name(self, segment: Dict[str, Any], naming_style: str) -> Dict[str, Any]:
        """Generate AI-powered segment name."""

        # Create cache key
        cache_key = self._create_cache_key(segment, naming_style)
        if cache_key in self.name_cache:
            return self.name_cache[cache_key]

        # Prepare prompt for AI
        prompt = self._build_naming_prompt(segment, naming_style)

        try:
            if self.api_provider == 'openai':
                result = self._call_openai_api(prompt)
            elif self.api_provider == 'anthropic':
                result = self._call_anthropic_api(prompt)
            else:
                # Fallback to rule-based
                result = self._generate_rule_based_name(segment, naming_style)

            # Cache the result
            self.name_cache[cache_key] = result
            return result

        except Exception as e:
            self.logger.logger.warning(f"AI naming failed: {str(e)}, falling back to rule-based")
            return self._generate_rule_based_name(segment, naming_style)

    def _generate_rule_based_name(self, segment: Dict[str, Any], naming_style: str) -> Dict[str, Any]:
        """Generate rule-based segment name using patterns."""

        rules = segment.get('rules', [])
        size = len(segment.get('user_ids', []))

        # Analyze rules to extract key characteristics
        characteristics = self._analyze_segment_characteristics(rules)

        # Generate primary name based on characteristics
        primary_name = self._construct_name_from_characteristics(characteristics, naming_style)

        # Generate alternatives
        alternatives = self._generate_alternative_names(characteristics, naming_style)

        return {
            'primary_name': primary_name,
            'rationale': f"Based on {characteristics['primary_driver']} characteristics with {size} users",
            'alternatives': alternatives,
            'confidence': 0.7  # Rule-based confidence
        }

    def _analyze_segment_characteristics(self, rules: List[str]) -> Dict[str, Any]:
        """Analyze segment rules to extract naming characteristics."""

        characteristics = {
            'value_tier': 'unknown',
            'engagement_level': 'unknown',
            'behavior_pattern': 'unknown',
            'primary_driver': 'behavioral'
        }

        # Analyze rules for value indicators
        for rule in rules:
            rule_lower = rule.lower()

            # Value tier analysis
            if 'avg_order_value' in rule_lower or 'aov' in rule_lower:
                if any(term in rule_lower for term in ['>', '>=', 'high']):
                    characteristics['value_tier'] = 'high'
                elif any(term in rule_lower for term in ['<', '<=', 'low']):
                    characteristics['value_tier'] = 'low'
                else:
                    characteristics['value_tier'] = 'mid'
                characteristics['primary_driver'] = 'value'

            # Engagement analysis
            if 'engagement' in rule_lower:
                if any(term in rule_lower for term in ['>', '>=', 'high']):
                    characteristics['engagement_level'] = 'high'
                elif any(term in rule_lower for term in ['<', '<=', 'low']):
                    characteristics['engagement_level'] = 'low'
                else:
                    characteristics['engagement_level'] = 'mid'
                characteristics['primary_driver'] = 'engagement'

            # Behavioral patterns
            if any(term in rule_lower for term in ['orders', 'purchase', 'frequency']):
                characteristics['behavior_pattern'] = 'transactional'
            elif any(term in rule_lower for term in ['email', 'communication']):
                characteristics['behavior_pattern'] = 'communicative'

        return characteristics

    def _construct_name_from_characteristics(self, characteristics: Dict[str, Any], style: str) -> str:
        """Construct segment name from characteristics."""

        if style == 'marketing_friendly':
            return self._marketing_friendly_name(characteristics)
        elif style == 'descriptive':
            return self._descriptive_name(characteristics)
        else:  # technical
            return self._technical_name(characteristics)

    def _marketing_friendly_name(self, characteristics: Dict[str, Any]) -> str:
        """Generate marketing-friendly name."""

        value_tier = characteristics['value_tier']
        engagement = characteristics['engagement_level']

        if value_tier == 'high' and engagement == 'high':
            return 'VIP Champions'
        elif value_tier == 'high' and engagement == 'mid':
            return 'Premium Prospects'
        elif value_tier == 'high':
            return 'High-Value Sleepers'
        elif value_tier == 'mid' and engagement == 'high':
            return 'Engaged Enthusiasts'
        elif value_tier == 'mid':
            return 'Core Customers'
        elif engagement == 'high':
            return 'Active Bargain Hunters'
        else:
            return 'Opportunity Seekers'

    def _descriptive_name(self, characteristics: Dict[str, Any]) -> str:
        """Generate descriptive name."""

        parts = []

        # Value component
        if characteristics['value_tier'] == 'high':
            parts.append('High-Value')
        elif characteristics['value_tier'] == 'low':
            parts.append('Budget-Conscious')
        elif characteristics['value_tier'] == 'mid':
            parts.append('Mid-Tier')

        # Engagement component
        if characteristics['engagement_level'] == 'high':
            parts.append('Highly Engaged')
        elif characteristics['engagement_level'] == 'low':
            parts.append('Low Engagement')
        elif characteristics['engagement_level'] == 'mid':
            parts.append('Moderately Engaged')

        # Base term
        parts.append('Cart Abandoners')

        return ' '.join(parts)

    def _technical_name(self, characteristics: Dict[str, Any]) -> str:
        """Generate technical name."""

        value_code = {
            'high': 'HV',
            'mid': 'MV',
            'low': 'LV',
            'unknown': 'UV'
        }.get(characteristics['value_tier'], 'UV')

        engagement_code = {
            'high': 'HE',
            'mid': 'ME',
            'low': 'LE',
            'unknown': 'UE'
        }.get(characteristics['engagement_level'], 'UE')

        return f"SEG_{value_code}_{engagement_code}"

    def _generate_alternative_names(self, characteristics: Dict[str, Any], style: str) -> List[str]:
        """Generate alternative names."""

        alternatives = []

        if style == 'marketing_friendly':
            if characteristics['value_tier'] == 'high':
                alternatives.extend(['Premium Customers', 'Elite Shoppers', 'VIP Segment'])
            if characteristics['engagement_level'] == 'high':
                alternatives.extend(['Super Engaged', 'Active Users', 'Power Users'])

        # Add generic alternatives
        alternatives.extend([
            f"{characteristics['value_tier'].title()} Value Segment",
            f"{characteristics['engagement_level'].title()} Engagement Group"
        ])

        return alternatives[:3]  # Return top 3

    def _build_naming_prompt(self, segment: Dict[str, Any], naming_style: str) -> str:
        """Build prompt for AI naming."""

        rules = segment.get('rules', [])
        size = len(segment.get('user_ids', []))
        scores = segment.get('scores', {})

        prompt = f"""
        You are a marketing expert tasked with creating compelling segment names for cart abandoner retention campaigns.

        Segment Details:
        - Size: {size} users
        - Rules: {', '.join(rules)}
        - Scores: {json.dumps(scores, indent=2) if scores else 'Not available'}

        Naming Style: {naming_style}

        Please provide:
        1. A primary segment name that is {naming_style}
        2. A brief rationale for the name choice
        3. 2-3 alternative names
        4. A confidence score (0-1) for the naming quality

        Requirements:
        - Names should be actionable for marketing teams
        - Avoid technical jargon unless style is 'technical'
        - Focus on customer value and behavior patterns
        - Keep names under 4 words when possible

        Return your response in JSON format:
        {{
            "primary_name": "Primary Name Here",
            "rationale": "Brief explanation",
            "alternatives": ["Alt 1", "Alt 2", "Alt 3"],
            "confidence": 0.85
        }}
        """

        return prompt.strip()

    def _call_openai_api(self, prompt: str) -> Dict[str, Any]:
        """Call OpenAI API for name generation."""

        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }

        data = {
            'model': self.model_name,
            'messages': [
                {'role': 'system', 'content': 'You are a marketing expert specializing in customer segmentation.'},
                {'role': 'user', 'content': prompt}
            ],
            'max_tokens': 500,
            'temperature': 0.7
        }

        response = requests.post(
            'https://api.openai.com/v1/chat/completions',
            headers=headers,
            json=data,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            content = result['choices'][0]['message']['content']

            # Parse JSON response
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                # Fallback parsing
                return self._parse_ai_response_fallback(content)
        else:
            raise Exception(f"OpenAI API error: {response.status_code}")

    def _call_anthropic_api(self, prompt: str) -> Dict[str, Any]:
        """Call Anthropic API for name generation."""

        headers = {
            'x-api-key': self.api_key,
            'Content-Type': 'application/json'
        }

        data = {
            'model': self.model_name,
            'max_tokens': 500,
            'messages': [{'role': 'user', 'content': prompt}]
        }

        response = requests.post(
            'https://api.anthropic.com/v1/messages',
            headers=headers,
            json=data,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            content = result['content'][0]['text']

            # Parse JSON response
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                return self._parse_ai_response_fallback(content)
        else:
            raise Exception(f"Anthropic API error: {response.status_code}")

    def _parse_ai_response_fallback(self, content: str) -> Dict[str, Any]:
        """Fallback parser for AI responses that aren't valid JSON."""

        # Extract name from common patterns
        lines = content.split('\n')
        primary_name = 'AI Generated Segment'
        rationale = 'Generated using AI analysis'
        alternatives = ['Alternative 1', 'Alternative 2']
        confidence = 0.8

        for line in lines:
            if 'primary_name' in line.lower() or 'name:' in line.lower():
                primary_name = line.split(':')[-1].strip().strip('"\'')
            elif 'rationale' in line.lower() or 'reason' in line.lower():
                rationale = line.split(':')[-1].strip().strip('"\'')

        return {
            'primary_name': primary_name,
            'rationale': rationale,
            'alternatives': alternatives,
            'confidence': confidence
        }

    def _generate_ai_description(self, segment: Dict[str, Any]) -> str:
        """Generate AI-powered description."""

        if not self.api_key:
            return self._generate_rule_based_description(segment)

        prompt = f"""
        Create a concise business description for this customer segment:

        Segment: {segment.get('name', 'Unknown')}
        Size: {len(segment.get('user_ids', []))} users
        Rules: {', '.join(segment.get('rules', []))}
        Scores: {json.dumps(segment.get('scores', {}), indent=2)}

        The description should:
        - Be 2-3 sentences
        - Focus on business value and campaign potential
        - Include key characteristics and recommendations
        - Be written for marketing stakeholders

        Example format: "This segment represents [key characteristics]. They show [performance indicators] and are ideal for [campaign types]. Recommended approach: [strategy]."
        """

        try:
            if self.api_provider == 'openai':
                response = self._call_openai_api(prompt)
                return response.get('primary_name', self._generate_rule_based_description(segment))
            else:
                return self._generate_rule_based_description(segment)
        except Exception as e:
            self.logger.logger.warning(f"AI description generation failed: {str(e)}")
            return self._generate_rule_based_description(segment)

    def _generate_rule_based_description(self, segment: Dict[str, Any]) -> str:
        """Generate rule-based description."""

        name = segment.get('name', 'This segment')
        size = len(segment.get('user_ids', []))
        rules = segment.get('rules', [])

        # Extract key characteristics
        value_indicators = [r for r in rules if 'avg_order_value' in r.lower()]
        engagement_indicators = [r for r in rules if 'engagement' in r.lower()]

        description_parts = [f"{name} contains {size:,} cart abandoners"]

        if value_indicators:
            description_parts.append("with distinct value characteristics")
        if engagement_indicators:
            description_parts.append("showing specific engagement patterns")

        description = f"{description_parts[0]} {' '.join(description_parts[1:])}. "

        # Add performance insight
        scores = segment.get('scores', {})
        if scores:
            overall_score = scores.get('overall_score', 0)
            if overall_score >= 0.7:
                description += "This high-performing segment shows strong conversion potential and is ideal for premium campaigns. "
            elif overall_score >= 0.5:
                description += "This segment offers good opportunities for targeted retention efforts. "
            else:
                description += "This segment may require careful strategy and cost-conscious approaches. "

        # Add recommendation
        description += "Recommended for personalized email campaigns and behavior-triggered offers."

        return description

    def _create_cache_key(self, segment: Dict[str, Any], naming_style: str) -> str:
        """Create cache key for segment naming."""

        # Create hash based on segment rules and style
        content = json.dumps({
            'rules': sorted(segment.get('rules', [])),
            'style': naming_style,
            'size_tier': self._get_size_tier(len(segment.get('user_ids', [])))
        }, sort_keys=True)

        return hashlib.md5(content.encode()).hexdigest()

    def _get_size_tier(self, size: int) -> str:
        """Get size tier for caching purposes."""
        if size >= 5000:
            return 'large'
        elif size >= 1000:
            return 'medium'
        else:
            return 'small'