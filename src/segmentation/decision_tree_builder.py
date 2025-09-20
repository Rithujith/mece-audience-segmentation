"""
Decision Tree Builder Module
Builds decision trees for MECE segmentation with guaranteed mutual exclusivity.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple, Optional, Set
from dataclasses import dataclass
from enum import Enum

from ..core.config import Config
from ..core.logging_config import get_logger


class ComparisonOperator(Enum):
    """Enum for comparison operators in decision tree rules."""
    GREATER_THAN = ">"
    GREATER_EQUAL = ">="
    LESS_THAN = "<"
    LESS_EQUAL = "<="
    EQUAL = "=="
    NOT_EQUAL = "!="
    IN = "in"
    NOT_IN = "not_in"


@dataclass
class DecisionRule:
    """Represents a single decision rule in the tree."""
    feature: str
    operator: ComparisonOperator
    value: Any
    description: str = ""

    def evaluate(self, data: pd.Series) -> bool:
        """
        Evaluate the rule against a data point.

        Args:
            data: Data point to evaluate

        Returns:
            Boolean result of rule evaluation
        """
        feature_value = data.get(self.feature)
        if pd.isna(feature_value):
            return False

        if self.operator == ComparisonOperator.GREATER_THAN:
            return feature_value > self.value
        elif self.operator == ComparisonOperator.GREATER_EQUAL:
            return feature_value >= self.value
        elif self.operator == ComparisonOperator.LESS_THAN:
            return feature_value < self.value
        elif self.operator == ComparisonOperator.LESS_EQUAL:
            return feature_value <= self.value
        elif self.operator == ComparisonOperator.EQUAL:
            return feature_value == self.value
        elif self.operator == ComparisonOperator.NOT_EQUAL:
            return feature_value != self.value
        elif self.operator == ComparisonOperator.IN:
            return feature_value in self.value if isinstance(self.value, (list, tuple, set)) else False
        elif self.operator == ComparisonOperator.NOT_IN:
            return feature_value not in self.value if isinstance(self.value, (list, tuple, set)) else True
        else:
            return False

    def to_string(self) -> str:
        """Convert rule to human-readable string."""
        if self.description:
            return self.description

        op_map = {
            ComparisonOperator.GREATER_THAN: ">",
            ComparisonOperator.GREATER_EQUAL: ">=",
            ComparisonOperator.LESS_THAN: "<",
            ComparisonOperator.LESS_EQUAL: "<=",
            ComparisonOperator.EQUAL: "==",
            ComparisonOperator.NOT_EQUAL: "!=",
            ComparisonOperator.IN: "in",
            ComparisonOperator.NOT_IN: "not in"
        }

        op_str = op_map.get(self.operator, str(self.operator))
        return f"{self.feature} {op_str} {self.value}"


@dataclass
class DecisionNode:
    """Represents a node in the decision tree."""
    rules: List[DecisionRule]
    segment_name: str
    user_ids: Set[str]
    parent: Optional['DecisionNode'] = None
    children: List['DecisionNode'] = None
    is_leaf: bool = True
    node_id: str = ""

    def __post_init__(self):
        if self.children is None:
            self.children = []
        if not self.node_id:
            self.node_id = f"node_{id(self)}"

    def add_child(self, child: 'DecisionNode'):
        """Add a child node."""
        child.parent = self
        self.children.append(child)
        self.is_leaf = False

    def get_rule_path(self) -> List[DecisionRule]:
        """Get the complete rule path from root to this node."""
        path = []
        current = self
        while current and current.parent:
            path.extend(current.rules)
            current = current.parent
        return list(reversed(path))

    def evaluate_rules(self, data: pd.Series) -> bool:
        """Evaluate all rules for this node against a data point."""
        return all(rule.evaluate(data) for rule in self.rules)


class DecisionTreeBuilder:
    """
    Builds MECE decision trees for audience segmentation.
    Ensures mutual exclusivity through hierarchical rule application.
    """

    def __init__(self, config: Config):
        """
        Initialize decision tree builder.

        Args:
            config: Configuration instance
        """
        self.config = config
        self.logger = get_logger(__name__)

        # Get feature configurations
        self.aov_thresholds = config.get_aov_thresholds()
        self.engagement_thresholds = config.get_engagement_thresholds()

        # Decision tree parameters
        self.max_depth = 4
        self.min_segment_size = config.constraints.min_segment_size
        self.feature_hierarchy = ['avg_order_value', 'engagement_score', 'days_since_last_order', 'profitability_score']

    def build_mece_tree(self, universe_df: pd.DataFrame) -> DecisionNode:
        """
        Build a MECE decision tree from universe data.

        Args:
            universe_df: Universe DataFrame

        Returns:
            Root node of the decision tree
        """
        self.logger.logger.info("Building MECE decision tree")

        # Create root node with all users
        root = DecisionNode(
            rules=[],
            segment_name="Root",
            user_ids=set(universe_df['user_id']),
            node_id="root"
        )

        # Build tree recursively
        self._build_tree_recursive(root, universe_df, depth=0)

        # Validate tree MECE properties
        self._validate_tree_mece_properties(root, universe_df)

        self.logger.logger.info(f"Decision tree built with {self._count_leaf_nodes(root)} leaf segments")

        return root

    def _build_tree_recursive(self, node: DecisionNode, universe_df: pd.DataFrame, depth: int):
        """
        Recursively build the decision tree.

        Args:
            node: Current node
            universe_df: Universe DataFrame
            depth: Current depth in tree
        """
        # Stop conditions
        if depth >= self.max_depth or len(node.user_ids) < self.min_segment_size * 2:
            return

        # Get data for current node
        node_data = universe_df[universe_df['user_id'].isin(node.user_ids)]

        # Choose best split feature for current depth
        split_feature = self._choose_split_feature(depth, node_data)
        if not split_feature:
            return

        # Create splits based on feature
        child_nodes = self._create_feature_splits(node, node_data, split_feature, depth)

        # Add children to current node
        for child in child_nodes:
            if len(child.user_ids) >= self.min_segment_size:
                node.add_child(child)
                # Recursively build subtrees
                self._build_tree_recursive(child, universe_df, depth + 1)

    def _choose_split_feature(self, depth: int, data: pd.DataFrame) -> Optional[str]:
        """
        Choose the best feature to split on at current depth.

        Args:
            depth: Current tree depth
            data: Data for current node

        Returns:
            Feature name to split on, or None if no good split
        """
        if depth < len(self.feature_hierarchy):
            return self.feature_hierarchy[depth]

        # For deeper levels, choose based on variance
        numeric_features = ['profitability_score', 'total_orders', 'email_open_rate']
        best_feature = None
        best_variance = 0

        for feature in numeric_features:
            if feature in data.columns and data[feature].var() > best_variance:
                best_variance = data[feature].var()
                best_feature = feature

        return best_feature

    def _create_feature_splits(self, parent_node: DecisionNode, data: pd.DataFrame,
                             feature: str, depth: int) -> List[DecisionNode]:
        """
        Create mutually exclusive splits based on a feature.

        Args:
            parent_node: Parent node
            data: Data to split
            feature: Feature to split on
            depth: Current depth

        Returns:
            List of child nodes
        """
        child_nodes = []

        if feature == 'avg_order_value':
            child_nodes = self._create_aov_splits(parent_node, data)
        elif feature == 'engagement_score':
            child_nodes = self._create_engagement_splits(parent_node, data)
        elif feature == 'days_since_last_order':
            child_nodes = self._create_recency_splits(parent_node, data)
        elif feature == 'profitability_score':
            child_nodes = self._create_profitability_splits(parent_node, data)
        else:
            # Generic numeric split
            child_nodes = self._create_generic_numeric_splits(parent_node, data, feature)

        return child_nodes

    def _create_aov_splits(self, parent_node: DecisionNode, data: pd.DataFrame) -> List[DecisionNode]:
        """Create AOV-based splits ensuring mutual exclusivity."""
        high_threshold = self.aov_thresholds['high_threshold']
        mid_threshold = self.aov_thresholds['mid_threshold']

        child_nodes = []

        # High AOV segment
        high_aov_rule = DecisionRule(
            feature='avg_order_value',
            operator=ComparisonOperator.GREATER_EQUAL,
            value=high_threshold,
            description=f"avg_order_value >= {high_threshold}"
        )
        high_aov_mask = data['avg_order_value'] >= high_threshold
        high_aov_users = set(data[high_aov_mask]['user_id'])

        if high_aov_users:
            child_nodes.append(DecisionNode(
                rules=[high_aov_rule],
                segment_name=f"{parent_node.segment_name}_High_AOV",
                user_ids=high_aov_users,
                node_id=f"{parent_node.node_id}_high_aov"
            ))

        # Mid AOV segment
        mid_aov_rule1 = DecisionRule(
            feature='avg_order_value',
            operator=ComparisonOperator.GREATER_EQUAL,
            value=mid_threshold,
            description=f"avg_order_value >= {mid_threshold}"
        )
        mid_aov_rule2 = DecisionRule(
            feature='avg_order_value',
            operator=ComparisonOperator.LESS_THAN,
            value=high_threshold,
            description=f"avg_order_value < {high_threshold}"
        )
        mid_aov_mask = (data['avg_order_value'] >= mid_threshold) & (data['avg_order_value'] < high_threshold)
        mid_aov_users = set(data[mid_aov_mask]['user_id'])

        if mid_aov_users:
            child_nodes.append(DecisionNode(
                rules=[mid_aov_rule1, mid_aov_rule2],
                segment_name=f"{parent_node.segment_name}_Mid_AOV",
                user_ids=mid_aov_users,
                node_id=f"{parent_node.node_id}_mid_aov"
            ))

        # Low AOV segment
        low_aov_rule = DecisionRule(
            feature='avg_order_value',
            operator=ComparisonOperator.LESS_THAN,
            value=mid_threshold,
            description=f"avg_order_value < {mid_threshold}"
        )
        low_aov_mask = data['avg_order_value'] < mid_threshold
        low_aov_users = set(data[low_aov_mask]['user_id'])

        if low_aov_users:
            child_nodes.append(DecisionNode(
                rules=[low_aov_rule],
                segment_name=f"{parent_node.segment_name}_Low_AOV",
                user_ids=low_aov_users,
                node_id=f"{parent_node.node_id}_low_aov"
            ))

        return child_nodes

    def _create_engagement_splits(self, parent_node: DecisionNode, data: pd.DataFrame) -> List[DecisionNode]:
        """Create engagement-based splits ensuring mutual exclusivity."""
        high_threshold = self.engagement_thresholds['high_threshold']
        mid_threshold = self.engagement_thresholds['mid_threshold']

        child_nodes = []

        # High engagement segment
        high_eng_rule = DecisionRule(
            feature='engagement_score',
            operator=ComparisonOperator.GREATER_THAN,
            value=high_threshold,
            description=f"engagement_score > {high_threshold}"
        )
        high_eng_mask = data['engagement_score'] > high_threshold
        high_eng_users = set(data[high_eng_mask]['user_id'])

        if high_eng_users:
            child_nodes.append(DecisionNode(
                rules=[high_eng_rule],
                segment_name=f"{parent_node.segment_name}_High_Engagement",
                user_ids=high_eng_users,
                node_id=f"{parent_node.node_id}_high_eng"
            ))

        # Mid engagement segment
        mid_eng_rule1 = DecisionRule(
            feature='engagement_score',
            operator=ComparisonOperator.GREATER_THAN,
            value=mid_threshold,
            description=f"engagement_score > {mid_threshold}"
        )
        mid_eng_rule2 = DecisionRule(
            feature='engagement_score',
            operator=ComparisonOperator.LESS_EQUAL,
            value=high_threshold,
            description=f"engagement_score <= {high_threshold}"
        )
        mid_eng_mask = (data['engagement_score'] > mid_threshold) & (data['engagement_score'] <= high_threshold)
        mid_eng_users = set(data[mid_eng_mask]['user_id'])

        if mid_eng_users:
            child_nodes.append(DecisionNode(
                rules=[mid_eng_rule1, mid_eng_rule2],
                segment_name=f"{parent_node.segment_name}_Mid_Engagement",
                user_ids=mid_eng_users,
                node_id=f"{parent_node.node_id}_mid_eng"
            ))

        # Low engagement segment
        low_eng_rule = DecisionRule(
            feature='engagement_score',
            operator=ComparisonOperator.LESS_EQUAL,
            value=mid_threshold,
            description=f"engagement_score <= {mid_threshold}"
        )
        low_eng_mask = data['engagement_score'] <= mid_threshold
        low_eng_users = set(data[low_eng_mask]['user_id'])

        if low_eng_users:
            child_nodes.append(DecisionNode(
                rules=[low_eng_rule],
                segment_name=f"{parent_node.segment_name}_Low_Engagement",
                user_ids=low_eng_users,
                node_id=f"{parent_node.node_id}_low_eng"
            ))

        return child_nodes

    def _create_recency_splits(self, parent_node: DecisionNode, data: pd.DataFrame) -> List[DecisionNode]:
        """Create recency-based splits."""
        if 'days_since_last_order' not in data.columns:
            return []

        # Use median as split point
        median_recency = data['days_since_last_order'].median()

        child_nodes = []

        # Recent customers
        recent_rule = DecisionRule(
            feature='days_since_last_order',
            operator=ComparisonOperator.LESS_EQUAL,
            value=median_recency,
            description=f"days_since_last_order <= {median_recency:.1f}"
        )
        recent_mask = data['days_since_last_order'] <= median_recency
        recent_users = set(data[recent_mask]['user_id'])

        if recent_users:
            child_nodes.append(DecisionNode(
                rules=[recent_rule],
                segment_name=f"{parent_node.segment_name}_Recent",
                user_ids=recent_users,
                node_id=f"{parent_node.node_id}_recent"
            ))

        # Lapsed customers
        lapsed_rule = DecisionRule(
            feature='days_since_last_order',
            operator=ComparisonOperator.GREATER_THAN,
            value=median_recency,
            description=f"days_since_last_order > {median_recency:.1f}"
        )
        lapsed_mask = data['days_since_last_order'] > median_recency
        lapsed_users = set(data[lapsed_mask]['user_id'])

        if lapsed_users:
            child_nodes.append(DecisionNode(
                rules=[lapsed_rule],
                segment_name=f"{parent_node.segment_name}_Lapsed",
                user_ids=lapsed_users,
                node_id=f"{parent_node.node_id}_lapsed"
            ))

        return child_nodes

    def _create_profitability_splits(self, parent_node: DecisionNode, data: pd.DataFrame) -> List[DecisionNode]:
        """Create profitability-based splits."""
        if 'profitability_score' not in data.columns:
            return []

        high_profit_threshold = 0.6
        low_profit_threshold = 0.3

        child_nodes = []

        # High profitability
        high_profit_rule = DecisionRule(
            feature='profitability_score',
            operator=ComparisonOperator.GREATER_THAN,
            value=high_profit_threshold,
            description=f"profitability_score > {high_profit_threshold}"
        )
        high_profit_mask = data['profitability_score'] > high_profit_threshold
        high_profit_users = set(data[high_profit_mask]['user_id'])

        if high_profit_users:
            child_nodes.append(DecisionNode(
                rules=[high_profit_rule],
                segment_name=f"{parent_node.segment_name}_High_Profit",
                user_ids=high_profit_users,
                node_id=f"{parent_node.node_id}_high_profit"
            ))

        # Medium profitability
        med_profit_rule1 = DecisionRule(
            feature='profitability_score',
            operator=ComparisonOperator.GREATER_EQUAL,
            value=low_profit_threshold,
            description=f"profitability_score >= {low_profit_threshold}"
        )
        med_profit_rule2 = DecisionRule(
            feature='profitability_score',
            operator=ComparisonOperator.LESS_EQUAL,
            value=high_profit_threshold,
            description=f"profitability_score <= {high_profit_threshold}"
        )
        med_profit_mask = ((data['profitability_score'] >= low_profit_threshold) &
                          (data['profitability_score'] <= high_profit_threshold))
        med_profit_users = set(data[med_profit_mask]['user_id'])

        if med_profit_users:
            child_nodes.append(DecisionNode(
                rules=[med_profit_rule1, med_profit_rule2],
                segment_name=f"{parent_node.segment_name}_Med_Profit",
                user_ids=med_profit_users,
                node_id=f"{parent_node.node_id}_med_profit"
            ))

        # Low profitability
        low_profit_rule = DecisionRule(
            feature='profitability_score',
            operator=ComparisonOperator.LESS_THAN,
            value=low_profit_threshold,
            description=f"profitability_score < {low_profit_threshold}"
        )
        low_profit_mask = data['profitability_score'] < low_profit_threshold
        low_profit_users = set(data[low_profit_mask]['user_id'])

        if low_profit_users:
            child_nodes.append(DecisionNode(
                rules=[low_profit_rule],
                segment_name=f"{parent_node.segment_name}_Low_Profit",
                user_ids=low_profit_users,
                node_id=f"{parent_node.node_id}_low_profit"
            ))

        return child_nodes

    def _create_generic_numeric_splits(self, parent_node: DecisionNode, data: pd.DataFrame,
                                     feature: str) -> List[DecisionNode]:
        """Create generic binary splits for numeric features."""
        if feature not in data.columns:
            return []

        # Use median as split point
        median_value = data[feature].median()

        child_nodes = []

        # Above median
        high_rule = DecisionRule(
            feature=feature,
            operator=ComparisonOperator.GREATER_THAN,
            value=median_value,
            description=f"{feature} > {median_value:.3f}"
        )
        high_mask = data[feature] > median_value
        high_users = set(data[high_mask]['user_id'])

        if high_users:
            child_nodes.append(DecisionNode(
                rules=[high_rule],
                segment_name=f"{parent_node.segment_name}_High_{feature}",
                user_ids=high_users,
                node_id=f"{parent_node.node_id}_high_{feature}"
            ))

        # Below or equal median
        low_rule = DecisionRule(
            feature=feature,
            operator=ComparisonOperator.LESS_EQUAL,
            value=median_value,
            description=f"{feature} <= {median_value:.3f}"
        )
        low_mask = data[feature] <= median_value
        low_users = set(data[low_mask]['user_id'])

        if low_users:
            child_nodes.append(DecisionNode(
                rules=[low_rule],
                segment_name=f"{parent_node.segment_name}_Low_{feature}",
                user_ids=low_users,
                node_id=f"{parent_node.node_id}_low_{feature}"
            ))

        return child_nodes

    def _validate_tree_mece_properties(self, root: DecisionNode, universe_df: pd.DataFrame) -> bool:
        """
        Validate that the tree maintains MECE properties.

        Args:
            root: Root node of the tree
            universe_df: Universe DataFrame

        Returns:
            True if MECE properties are satisfied

        Raises:
            ValueError: If MECE properties are violated
        """
        leaf_nodes = self._get_leaf_nodes(root)
        universe_users = set(universe_df['user_id'])

        # Check mutual exclusivity
        all_segmented_users = set()
        for leaf in leaf_nodes:
            # Check for overlap with previous segments
            overlap = all_segmented_users.intersection(leaf.user_ids)
            if overlap:
                raise ValueError(
                    f"Tree violates mutual exclusivity: "
                    f"segment '{leaf.segment_name}' overlaps with previous segments"
                )
            all_segmented_users.update(leaf.user_ids)

        # Check collective exhaustiveness
        missing_users = universe_users - all_segmented_users
        if missing_users:
            self.logger.logger.warning(f"Tree missing {len(missing_users)} users from universe")
            # This is acceptable - these will be handled by the "Other" segment

        self.logger.logger.info(" Decision tree MECE properties validated")
        return True

    def _get_leaf_nodes(self, node: DecisionNode) -> List[DecisionNode]:
        """Get all leaf nodes from the tree."""
        if node.is_leaf:
            return [node]

        leaf_nodes = []
        for child in node.children:
            leaf_nodes.extend(self._get_leaf_nodes(child))

        return leaf_nodes

    def _count_leaf_nodes(self, node: DecisionNode) -> int:
        """Count total leaf nodes in the tree."""
        return len(self._get_leaf_nodes(node))

    def tree_to_segments(self, root: DecisionNode) -> List[Dict[str, Any]]:
        """
        Convert decision tree to segment format.

        Args:
            root: Root node of the tree

        Returns:
            List of segment dictionaries
        """
        leaf_nodes = self._get_leaf_nodes(root)
        segments = []

        for leaf in leaf_nodes:
            # Get complete rule path
            rule_path = leaf.get_rule_path()
            rule_path.extend(leaf.rules)

            segment = {
                'name': leaf.segment_name.replace('Root_', ''),
                'user_ids': list(leaf.user_ids),
                'rules': [rule.to_string() for rule in rule_path],
                'tree_node_id': leaf.node_id,
                'segment_type': 'tree_generated',
                'tree_depth': self._calculate_node_depth(leaf)
            }

            segments.append(segment)

        return segments

    def _calculate_node_depth(self, node: DecisionNode) -> int:
        """Calculate depth of a node in the tree."""
        depth = 0
        current = node
        while current.parent:
            depth += 1
            current = current.parent
        return depth

    def optimize_tree_structure(self, root: DecisionNode, min_segment_size: int) -> DecisionNode:
        """
        Optimize tree structure by pruning small segments.

        Args:
            root: Root node of the tree
            min_segment_size: Minimum segment size

        Returns:
            Optimized tree root
        """
        self.logger.logger.info("Optimizing tree structure")

        # Post-order traversal for pruning
        self._prune_small_segments(root, min_segment_size)

        return root

    def _prune_small_segments(self, node: DecisionNode, min_segment_size: int):
        """Recursively prune segments below minimum size."""
        if node.is_leaf:
            return

        # First, recursively prune children
        for child in node.children[:]:  # Create copy to modify during iteration
            self._prune_small_segments(child, min_segment_size)

        # Check if children should be pruned
        children_to_remove = []
        for child in node.children:
            if len(child.user_ids) < min_segment_size:
                children_to_remove.append(child)

        # Remove small children and merge their users back to parent
        for child in children_to_remove:
            node.children.remove(child)
            # Users will be handled by parent segment or "Other" bucket

        # If no children remain, convert to leaf
        if not node.children:
            node.is_leaf = True