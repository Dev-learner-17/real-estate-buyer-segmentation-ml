# Data Dictionary

## properties.csv
| Column Name | Data Type | Description |
|-------------|-----------|-------------|
| property_id | String | Unique identifier for the property |
| floor_area_sqft | Float | Total floor area in square feet |
| unit_category | String | Type of property (e.g., Office, Residential) |
| tower_number | Integer | Identifier for the building/tower |
| unit_number | Integer | Identifier for the specific unit |
| txn_month | Integer | Month of the transaction (1-12) |
| txn_year | Integer | Year of the transaction |
| price | Float | Transaction price in USD |

## clients.csv
| Column Name | Data Type | Description |
|-------------|-----------|-------------|
| client_id | String | Unique identifier for the client |
| age | Integer | Age of the client |
| satisfaction_score | Float | Survey satisfaction score (0-10) |
| corp_flag | Boolean | Is the client a corporate entity? |
| loan_flag | Boolean | Did the client require a loan? |
| gender_flag | String | Gender identifier (if applicable) |
| invest_intent | String | Intent of investment (e.g., Rental, Resale) |
| country | String | Client's country of residence |
| referral_channel | String | How the client was referred |
| segment_id | Integer | Assigned buyer segment ID |
