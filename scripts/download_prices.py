"""Download daily closes from Yahoo Finance into the CSV format used by run_analysis.py.

    pip install yfinance
    python scripts/download_prices.py AMZN JPM GC=F BTC-USD --start 2024-04-01 --end 2025-03-31 -o data/my_prices.csv
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()

    import yfinance as yf

    data = yf.download(args.tickers, start=args.start, end=args.end, auto_adjust=True, progress=False)
    closes = data["Close"][args.tickers]
    closes.index.name = "Date"
    closes.to_csv(args.output, float_format="%.10g")
    print(f"Wrote {closes.shape[0]} rows x {closes.shape[1]} assets to {args.output}")


if __name__ == "__main__":
    main()
