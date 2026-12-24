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
Date:-Today
Demand=Customer_orders
If Customer_Orders is blank and there was no stockout, demand = Units_Sold
If Customer_Orders is blank and there was a stockout, demand is unknown 
Balance
Closing=Opening+Recievd-Sold
for next day opening=closing of last day 

Architecture:-

       Read Input
          
       Data Clean(remove blank lines)

       Analysis
       (
        Weightated Average Daily Demand
        Days to cover=Stock_today/Forcast_demand
        Projected_Stock=today+incoming-forcast_dailydemand*days
        Shortfall=max(0,-min(projected_stock))
       )
       For 7 days demand we use Earliest Due date first algo 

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
        Calculate cosine similarity between the query vector and each note vector:
        similarity(q,d)=dot(q,d)/(||q||*||d||)

        Rank notes by similarity from highest to lowest
        Check the ranked notes for product/supplier/warehouse applicability,
        effective date, and status (current, provisional, or superseded)
        Keep certainty separate from similarity (confirmed or unconfirmed)
       )
       What we can do before the Deadlines(
        Move stock from another warehouse
        Buy From the alternative supplier 
       )
       output 
       Table(Product_id,Risk Score, shortfall, projected_stock)
      
       what we can do(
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
   Use the latest input date as the forecast start date, not the computer's date.
   For each product and warehouse, calculate the existing weighted-average demand.
   Project stock for 7 days using opening stock + due receipts - forecast demand.
   Return projected stock, shortfall, and risk for each day.

3. search_notes(query, notes)
   Tokenize query and note text using the same lowercase/stop-word rules.
   Calculate TF-IDF vectors and cosine similarity; sort notes by score.
   Return the top 3 applicable notes with ID, title, score, status, date, and excerpt.
   Treat score as relevance only; do not treat it as certainty.

4. suggest_actions(shortage, stock, suppliers, notes)
   Add a transfer only if the source warehouse has surplus after its own needs.
   Add a supplier option only if the supplier is allowed by current notes.
   Show quantity, arrival date, deadline fit, cost, approval, risks, and source ID.
   If required data is missing, show "Unknown"; do not claim the option is feasible.

5. display_result(forecast, notes, actions)
   Show the risk/shortfall table, then relevant note excerpts and possible actions.
   If no applicable note or supported action exists, say so; do not guess.

The functions above use ordinary code and fixed rules; no LLM or AI service is used.