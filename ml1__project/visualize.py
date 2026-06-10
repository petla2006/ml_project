# visualize.py

import graphviz
from my_ml_lib.nn.autograd import Value  
import numpy as np


def get_all_nodes_and_edges(root_node: Value):
    """
    Performs a backward traversal from the root_node
    to find all unique Value nodes and the directed edges connecting them
    in the computation graph.

    Args:
        root_node (Value): The final node in the graph (e.g., the loss Value object).

    Returns:
        tuple: (nodes, edges)
               nodes (set): A set containing all Value objects found during traversal.
               edges (set): A set of tuples (parent_Value, child_Value) representing
                            the directed edges: parent -> child.
    """

    print("Initializing sets for nodes, edges, and visited in get_all_nodes_and_edges.")
    nodes, edges, visited = set(), set(), set()

    print("Implementing the recursive graph traversal logic in get_all_nodes_and_edges.")

    def build_graph(v):
        """Recursively traverse backward through the computation graph."""
        if v in visited:
            return
        visited.add(v)
        nodes.add(v)
        for parent in v._prev:
            edges.add((parent, v))
            build_graph(parent)

    print("Starting the traversal from the root_node in get_all_nodes_and_edges.")
    build_graph(root_node)

    print("Traversal complete. Returning nodes and edges.")
    return nodes, edges


def draw_dot(root_node: Value, format='svg', rankdir='LR'):
    """
    Generates a visualization of the computation graph using graphviz.

    Args:
        root_node (Value): The final node of the graph to visualize (e.g., loss).
        format (str): Output format ('svg', 'png', etc.). Default 'svg'.
        rankdir (str): Graph layout direction ('LR' or 'TB'). Default 'LR'.

    Returns:
        graphviz.Digraph: The graph object ready for rendering.
    """
    assert rankdir in ['LR', 'TB']

    nodes, edges = get_all_nodes_and_edges(root_node)

    dot = graphviz.Digraph(format=format, graph_attr={'rankdir': rankdir})

    for n in nodes:
        uid = str(id(n))  

        data_str = (
            f"shape={n.data.shape}"
            if hasattr(n, "data")
            and isinstance(n.data, np.ndarray)
            and n.data.ndim > 0
            else f"{getattr(n, 'data', '?'):.4f}"
        )
        grad_str = (
            f"shape={n.grad.shape}"
            if hasattr(n, "grad")
            and isinstance(n.grad, np.ndarray)
            and n.grad.ndim > 0
            else f"{getattr(n, 'grad', '?'):.4f}"
        )
        label_str = f" | {getattr(n, 'label', '')}" if getattr(n, "label", "") else ""

        node_label = f"{{ data {data_str} | grad {grad_str}{label_str} }}"
        dot.node(name=uid, label=node_label, shape="record")

        op = getattr(n, "_op", "")
        if op:
            op_uid = uid + op  
            dot.node(name=op_uid, label=op, shape="oval")  
            dot.edge(op_uid, uid)  

    for n1, n2 in edges:  
        parent_uid = str(id(n1))
        child_op = getattr(n2, "_op", "")
        if child_op: 
            child_op_uid = str(id(n2)) + child_op
            dot.edge(parent_uid, child_op_uid)

    return dot


if __name__ == "__main__":
    print("\n--- Visualization Example ---")

    # d = a*b + c*a
    a = Value(2.0, label="a")
    b = Value(-3.0, label="b")
    c = Value(10.0, label="c")

    e = a * b
    e.label = "e"
    f = c * a
    f.label = "f"
    d = e + f
    d.label = "d"

    print("Generating example computation graph...")
    dot_graph = draw_dot(d)

    if dot_graph:
        try:
            output_filename = "example_computation_graph"
            dot_graph.render(output_filename, view=False)
            print(f" Example graph saved as {output_filename}.* (e.g., .svg or .png)")
            print("Include this generated graph in your report for Problem 4.")
        except graphviz.backend.execute.ExecutableNotFound:
            print("\n--- Graphviz Error ---")
            print("Graphviz executable not found. Visualization not saved.")
            print("Please install Graphviz (from www.graphviz.org)")
            print("and ensure the 'dot' command is available in your system's PATH.")
            print("----------------------\n")
        except Exception as e:
            print(f"An error occurred during graph rendering: {e}")
    else:
        print("Graph generation failed (likely due to traversal error).")       



    from my_ml_lib.nn.modules.containers import Sequential
    from my_ml_lib.nn.modules.linear import Linear
    from my_ml_lib.nn.modules.base import Module

    # Define simple ReLU module
    class ReLU(Module):
        def __call__(self, x: Value) -> Value:
            return x.relu()

    # Build Sequential model: Linear(2, 3) -> ReLU()
    model = Sequential(
        Linear(2, 3, bias=True),
        ReLU()
    )

    # Single input sample (1x2)
    x_input = np.array([[1.0, -2.0]])  # shape (1, 2)
    x_val = Value(x_input, label="x")

    output_val = model(x_val)
    output_val.label = "output"

    dot_graph_mlp = draw_dot(output_val)

    if dot_graph_mlp:
        try:
            output_filename = "tiny_mlp_graph"
            dot_graph_mlp.render(output_filename, view=False)
       
        except graphviz.backend.execute.ExecutableNotFound:
            print("\n--- Graphviz Error ---")
            print("Graphviz executable not found. Please install Graphviz from https://graphviz.org")
        except Exception as e:
            print(f"Error during rendering: {e}")
    else:
        print("Graph generation failed — check autograd Value connections.")
