Problems:-
1.Messy data
2.Do not have exact Demand(Like suddenly 40% rise in orders)
3.Missing Information (Some blank lines)

What Information We are given
1. Warehouse(three)
2. Suppliers (Six)
3. Demand (how many units will customers want in the next 7 days?)
4. Supply 
5. Information (supplier notices and policies)


Scope
Forcast:- Next 7 days Demand every product x warehouse pair 
shortage risk

Assumptions:-
Forecast cutoff = latest valid date in the input data; forecast starts the next day.
Demand = Customer_Orders
If Customer_Orders is blank and stockout is confirmed false, demand = Units_Sold.
If Customer_Orders is blank and stockout is true or unknown, demand is unknown.
The current workbook has no Stockout column, so blank Customer_Orders values stay unknown.
Balance:
Closing = Opening + Received - Sold
For the next day, opening stock = previous day's closing stock.



Architecture:-

       Read Input
          
       Data Clean(remove blank lines)

       Analysis
       (
        ML demand forecast for each product-warehouse pair
        One-hot encode product and warehouse; also use weekday, promotion flag,
        demand lags (1, 7, 14 days), and previous 7-day average
        Days_to_cover = Current_Stock / Average_Daily_ML_Forecast
        Project stock one day at a time:
        Projected_Stock_d = Previous_Projected_Stock
                            + Receipts_Due_d - ML_Forecast_Demand_d
        Shortfall=max(0,-min(projected_stock))
       )
       Apply incoming receipts in promised-date order (earliest due date first).

       Risk Score(
        0 projected_stock_day>=10
        1 projected_stock_day 7 to 10
        2 below 7
       )
       
       Search Operational Notes
       (
        Normalize-lowercase and token and remove common stop words 
        calculate TF-IDF weights:
        TF(t,d)=count(t,d)/number_of_terms(d)
        N=total number of notes
        document_frequency(t)=number of notes containing t
        IDF(t)=ln((N+1)/(document_frequency(t)+1))+1
        weight(t,d)=TF(t,d)*IDF(t)
         Calculate keyword cosine similarity between query and note vectors.
         Also encode the query and notes locally with
         sentence-transformers/all-MiniLM-L6-v2 and calculate semantic cosine similarity.
         Combined score = 0.4 * keyword score + 0.6 * semantic score.

         Rank notes by combined score from highest to lowest.
        Check the ranked notes for product/supplier/warehouse applicability,
        effective date, and status (current, provisional, or superseded)
         Keep relevance separate from certainty (confirmed or unconfirmed).
         Queries and notes stay local; no external AI service is used.
       )
      
       output 
       Table(Product_id,Risk Score, shortfall, projected_stock)
      
       what we can do before the deadlines(
        Option,Quantity	,Arrives by	,Before deadline?,	Extra cost,	Sure or unsure,	Needs approval,	Risks
        two options
        1.Move Stock from another warehouse
        2.Buy From the altwenative supplier
       )

       User Query Answering(
       Display answer if match found
       Answer:

       Important details:
       Confirmed or unconfirmed
       Missing info(what is unknown or inconsistent) 
       Recommended next step if have other wisw no action specified.
      

       If there is no applicable matching note, display:
       Answer:-I couldn't find an applicable note to answer this question.)

Implementation:-

Data objects:
DailyRecord = date, product_id, warehouse_id, orders, sold, stockout, received, stock
Note = id, title, text, status, effective_date, product_id, supplier_id, warehouse_id

1. clean_data(records)
   Remove empty rows. Demand = orders; if blank, use sold only when stockout is false.
   If stockout is true and orders is blank, keep demand unknown.

2. forecast_stock(records)
   Use the latest input date as the cutoff; forecast the following 7 days.
   Train one Random Forest regression model across product-warehouse pairs.
   One-hot encode product and warehouse IDs. Also use weekday, promotion flag,
   demand lags (1, 7, 14), and the previous 7-day demand average as features.
   Train only on rows with known demand; do not treat unknown demand as zero.
   Impute missing numeric lag features with the training-data median.
   Predict each day recursively, using earlier predictions as later-day lags.
   Assume no future promotion unless a promotion schedule is provided.
   For future receipts, use open purchase orders due after the cutoff.
   If delivered quantity is blank on an open order, count the full ordered
   quantity as an estimate and mark the receipt as estimated.
   Test chronologically on the final 14 days using rolling one-day-ahead
   predictions. Compare MAE with a weighted-average baseline; keep the
   weighted average as a comparison only, not the production forecast.
   Project stock using the latest closing stock and receipts due on each day.
   Return forecast demand, projected stock, shortfall, and risk for each day.

3. search_notes(query, notes)
   Combine TF-IDF keyword similarity with local sentence-embedding meaning similarity.
   Weight meaning similarity at 0.6 and keyword similarity at 0.4; sort by the
   combined score.
   Filter by product/supplier/warehouse applicability, effective date, and status.
   Return the top 3 applicable notes with one combined score, status, date,
   and excerpt. Treat relevance as separate from certainty.

4. suggest_actions(shortage, stock, suppliers, notes)
   Add a transfer only if the source warehouse has surplus after its own needs.
   Add a supplier option only if the supplier is allowed by current notes.
   Show quantity, arrival date, deadline fit, cost, approval, risks, and source ID.
   If required data is missing, show "Unknown"; do not claim the option is feasible.

5. display_result(forecast, notes, actions)
   Show the risk/shortfall table, then relevant note excerpts and possible actions.
   If no applicable note or supported action exists, say so; do not guess.
   Use a Streamlit web interface for the demo.

The demand forecaster is a locally trained ML model. Inventory projections,
risk scoring, note search, and action suggestions use code and fixed rules.
Demand forecasting and note search run locally; no LLM or external AI service
is used. The project requires scikit-learn, sentence-transformers, and Streamlit.
The sentence embedding model is downloaded when semantic search is first used.
