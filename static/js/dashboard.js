async function fetchJson(url) {
    const response = await fetch(url, { credentials: "same-origin" });
    if (!response.ok) {
        throw new Error(`Failed to fetch ${url}`);
    }
    return response.json();
}

function drawHeatmap(canvas, heatmap) {
    const ctx = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;
    const cols = 24;
    const rows = heatmap.amount_bin_labels.length;

    const cellW = width / cols;
    const cellH = height / rows;

    ctx.clearRect(0, 0, width, height);

    const maxVal = Math.max(1, ...heatmap.points.map((p) => p.value));

    for (let y = 0; y < rows; y += 1) {
        for (let x = 0; x < cols; x += 1) {
            const point = heatmap.points.find((p) => p.x === x && p.y === y);
            const value = point ? point.value : 0;
            const alpha = value / maxVal;
            ctx.fillStyle = `rgba(210, 59, 59, ${0.08 + alpha * 0.85})`;
            ctx.fillRect(x * cellW, y * cellH, cellW - 1, cellH - 1);
        }
    }

    ctx.fillStyle = "#10233a";
    ctx.font = "12px Manrope";
    heatmap.amount_bin_labels.forEach((label, index) => {
        ctx.fillText(label, 6, index * cellH + 14);
    });
}

function renderAlerts(alertPayload) {
    const banner = document.getElementById("fraud-alert");
    if (!banner) return;

    if (!alertPayload.alerts || alertPayload.alerts.length === 0) {
        banner.classList.add("hidden");
        banner.textContent = "";
        return;
    }

    const latest = alertPayload.alerts[0];
    banner.classList.remove("hidden");
    banner.textContent = `ALERT: Fraud transaction detected. TXN ${latest.transaction_id || "Unknown"} | Amount Rs ${latest.amount} | ${latest.created_at}`;
}

async function initDashboard() {
    try {
        const [stats, heatmap, alerts] = await Promise.all([
            fetchJson("/api/dashboard/stats"),
            fetchJson("/api/dashboard/heatmap"),
            fetchJson("/api/dashboard/alerts"),
        ]);

        document.getElementById("stat-total").textContent = stats.total;
        document.getElementById("stat-fraud").textContent = stats.fraud;
        document.getElementById("stat-suspicious").textContent = stats.suspicious;
        document.getElementById("stat-safe").textContent = stats.safe;
        document.getElementById("stat-rate").textContent = `${stats.fraud_percentage}%`;

        const trendCtx = document.getElementById("trendChart").getContext("2d");
        new Chart(trendCtx, {
            type: "line",
            data: {
                labels: stats.trend.map((x) => x.day),
                datasets: [
                    {
                        label: "Total Transactions",
                        data: stats.trend.map((x) => x.count),
                        borderColor: "#0f9d8c",
                        backgroundColor: "rgba(15,157,140,0.18)",
                        tension: 0.32,
                        fill: true,
                    },
                    {
                        label: "Fraudulent Transactions",
                        data: stats.trend.map((x) => x.fraud_count),
                        borderColor: "#d23b3b",
                        backgroundColor: "rgba(210,59,59,0.18)",
                        tension: 0.32,
                        fill: true,
                    },
                ],
            },
        });

        const amountCtx = document.getElementById("amountChart").getContext("2d");
        new Chart(amountCtx, {
            type: "bar",
            data: {
                labels: stats.amount_distribution.map((x) => x.bucket),
                datasets: [
                    {
                        label: "Count",
                        data: stats.amount_distribution.map((x) => x.count),
                        backgroundColor: ["#0f9d8c", "#1f7a8c", "#f4a300", "#d23b3b"],
                    },
                ],
            },
        });

        const canvas = document.getElementById("heatmapCanvas");
        drawHeatmap(canvas, heatmap);
        renderAlerts(alerts);

        setInterval(async () => {
            try {
                const alertData = await fetchJson("/api/dashboard/alerts");
                renderAlerts(alertData);
            } catch (err) {
                console.error(err);
            }
        }, 6000);
    } catch (err) {
        console.error(err);
    }
}

window.addEventListener("DOMContentLoaded", initDashboard);
