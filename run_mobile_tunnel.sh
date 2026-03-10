#!/bin/bash
# run_mobile_tunnel.sh
# Local Mobile Tunnel helper for Streamlit
echo "Starting Streamlit locally in the background..."
streamlit run dashboard.py --server.port=8501 --server.address=127.0.0.1 > streamlit.log 2>&1 &
STREAMLIT_PID=$!

echo "Starting Pinggy tunnel on port 8501..."
echo "When the tunnel starts, scan the QR code or use the provided URL on your mobile device."
ssh -p 443 -R0:localhost:8501 a.pinggy.io

# When ssh exits, kill the streamlit process
echo "Stopping local Streamlit..."
kill $STREAMLIT_PID
