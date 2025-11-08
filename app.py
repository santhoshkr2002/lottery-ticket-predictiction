from flask import Flask, request, jsonify
from agent import process_input

app = Flask(__name__)

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        # Parse JSON input
        data = request.get_json()
        if not data or 'user_input' not in data:
            return jsonify({"error": "Missing 'user_input' in request body"}), 400

        # Prepare the initial state
        state = {
            "user_input": data['user_input']
        }

        # Process the state using analyzernode
        result = process_input(state)

        # Return the result as JSON
        return jsonify(result), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)