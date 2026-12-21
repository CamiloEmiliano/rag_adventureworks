\set ON_ERROR_STOP on

INSERT INTO person.person (
    businessentityid,
    persontype,
    title,
    firstname,
    middlename,
    lastname,
    emailpromotion,
    modifieddate
)
VALUES
    (1, 'EM', 'Mr.', 'Ken', 'J', 'Sanchez', 0, '2014-06-01'),
    (2, 'EM', 'Ms.', 'Terri', 'Lee', 'Duffy', 1, '2014-06-01'),
    (3, 'EM', 'Mr.', 'Roberto', NULL, 'Tamburello', 0, '2014-06-01'),
    (4, 'EM', 'Mr.', 'Rob', NULL, 'Walters', 2, '2014-06-01'),
    (5, 'EM', 'Ms.', 'Gail', 'A', 'Erickson', 0, '2014-06-01'),
    (6, 'EM', 'Mr.', 'Jossef', 'H', 'Goldberg', 1, '2014-06-01'),
    (7, 'EM', 'Mr.', 'Dylan', 'A', 'Miller', 2, '2014-06-01'),
    (8, 'EM', 'Ms.', 'Diane', 'L', 'Margheim', 0, '2014-06-01'),
    (101, 'IN', 'Ms.', 'Cora', NULL, 'Inman', 0, '2014-06-01'),
    (102, 'IN', 'Mr.', 'Owen', NULL, 'Brooks', 1, '2014-06-01'),
    (103, 'IN', 'Ms.', 'Nora', NULL, 'Kim', 0, '2014-06-01');

INSERT INTO humanresources.department (
    departmentid,
    name,
    groupname,
    modifieddate
)
VALUES
    (1, 'Engineering', 'Research and Development', '2014-06-01'),
    (2, 'Tool Design', 'Research and Development', '2014-06-01'),
    (3, 'Sales', 'Sales and Marketing', '2014-06-01'),
    (4, 'Production', 'Manufacturing', '2014-06-01'),
    (5, 'Human Resources', 'Executive General and Administration', '2014-06-01');

INSERT INTO humanresources.employee (
    businessentityid,
    nationalidnumber,
    loginid,
    jobtitle,
    birthdate,
    maritalstatus,
    gender,
    hiredate,
    salariedflag,
    vacationhours,
    sickleavehours,
    currentflag,
    modifieddate
)
VALUES
    (1, '295847284', 'adventure-works\\ken0', 'Senior Tool Designer', '1963-03-02', 'S', 'M', '2012-04-16', true, 48, 20, true, '2014-06-01'),
    (2, '245797967', 'adventure-works\\terri0', 'Vice President of Engineering', '1965-09-01', 'S', 'F', '2010-05-31', true, 45, 16, true, '2014-06-01'),
    (3, '509647174', 'adventure-works\\roberto0', 'Sales Representative', '1967-12-13', 'M', 'M', '2011-05-31', false, 35, 12, true, '2014-06-01'),
    (4, '112457891', 'adventure-works\\rob0', 'Sales Representative', '1971-07-01', 'S', 'M', '2012-05-31', false, 30, 10, true, '2014-06-01'),
    (5, '695256908', 'adventure-works\\gail0', 'Design Engineer', '1980-04-17', 'M', 'F', '2013-01-05', true, 28, 8, true, '2014-06-01'),
    (6, '998320692', 'adventure-works\\jossef0', 'Production Technician', '1978-11-22', 'M', 'M', '2011-09-30', false, 24, 8, true, '2014-06-01'),
    (7, '134969118', 'adventure-works\\dylan0', 'Sales Representative', '1975-06-24', 'S', 'M', '2012-11-12', false, 18, 6, true, '2014-06-01'),
    (8, '811994146', 'adventure-works\\diane0', 'Human Resources Manager', '1973-08-12', 'M', 'F', '2014-02-03', true, 21, 7, true, '2014-06-01');

INSERT INTO humanresources.employeedepartmenthistory (
    businessentityid,
    departmentid,
    startdate,
    enddate,
    modifieddate
)
VALUES
    (1, 1, '2012-04-16', NULL, '2014-06-01'),
    (2, 1, '2010-05-31', NULL, '2014-06-01'),
    (3, 3, '2011-05-31', NULL, '2014-06-01'),
    (4, 3, '2012-05-31', NULL, '2014-06-01'),
    (5, 2, '2013-01-05', NULL, '2014-06-01'),
    (6, 4, '2011-09-30', NULL, '2014-06-01'),
    (7, 3, '2012-11-12', NULL, '2014-06-01'),
    (8, 5, '2014-02-03', NULL, '2014-06-01');

INSERT INTO production.location (
    locationid,
    name,
    costrate,
    availability,
    modifieddate
)
VALUES
    (1, 'Tool Crib', 0, 80.00, '2014-06-01'),
    (2, 'Frame Welding', 22.5000, 64.00, '2014-06-01'),
    (3, 'Finished Goods Storage', 0, 120.00, '2014-06-01');

INSERT INTO production.product (
    productid,
    name,
    productnumber,
    makeflag,
    finishedgoodsflag,
    color,
    standardcost,
    listprice,
    productline,
    class,
    style,
    sellstartdate,
    modifieddate
)
VALUES
    (1001, 'Road-150 Red, 44', 'BK-R68R-44', true, true, 'Red', 2171.2942, 3374.9900, 'R', 'H', 'U', '2011-05-31', '2014-06-01'),
    (1002, 'Mountain-200 Black, 38', 'BK-M68B-38', true, true, 'Black', 1251.9813, 2294.9900, 'M', 'H', 'U', '2011-05-31', '2014-06-01'),
    (1003, 'Touring-1000 Yellow, 54', 'BK-T79Y-54', true, true, 'Yellow', 1481.6729, 2384.0700, 'T', 'H', 'U', '2011-05-31', '2014-06-01'),
    (1004, 'Long-Sleeve Logo Jersey, L', 'LJ-0192-L', false, true, 'Multi', 31.2009, 49.9900, 'S', 'L', 'U', '2011-05-31', '2014-06-01'),
    (1005, 'Sport-100 Helmet, Blue', 'HL-U509-B', false, true, 'Blue', 13.0863, 34.9900, 'S', 'L', 'U', '2011-05-31', '2014-06-01');

INSERT INTO production.productinventory (
    productid,
    locationid,
    shelf,
    bin,
    quantity,
    modifieddate
)
VALUES
    (1001, 1, 'A', 1, 18, '2014-06-01'),
    (1001, 3, 'A', 2, 44, '2014-06-01'),
    (1002, 2, 'B', 1, 12, '2014-06-01'),
    (1002, 3, 'B', 2, 36, '2014-06-01'),
    (1003, 3, 'C', 1, 28, '2014-06-01'),
    (1004, 3, 'D', 1, 180, '2014-06-01'),
    (1005, 3, 'D', 2, 240, '2014-06-01');

INSERT INTO sales.salesterritory (
    territoryid,
    name,
    countryregioncode,
    "group",
    salesytd,
    saleslastyear,
    costytd,
    costlastyear,
    modifieddate
)
VALUES
    (1, 'Northwest', 'US', 'North America', 0, 0, 0, 0, '2014-06-01'),
    (2, 'Northeast', 'US', 'North America', 0, 0, 0, 0, '2014-06-01'),
    (3, 'Central', 'US', 'North America', 0, 0, 0, 0, '2014-06-01');

INSERT INTO sales.customer (
    customerid,
    personid,
    storeid,
    territoryid,
    modifieddate
)
VALUES
    (1, 101, NULL, 1, '2014-06-01'),
    (2, 102, NULL, 2, '2014-06-01'),
    (3, 103, NULL, 3, '2014-06-01');

INSERT INTO sales.salesperson (
    businessentityid,
    territoryid,
    salesquota,
    bonus,
    commissionpct,
    salesytd,
    saleslastyear,
    modifieddate
)
VALUES
    (3, 1, 250000, 5000, 0.0120, 0, 0, '2014-06-01'),
    (4, 2, 240000, 4500, 0.0120, 0, 0, '2014-06-01'),
    (7, 3, 230000, 4000, 0.0120, 0, 0, '2014-06-01');

WITH generated_orders AS (
    SELECT
        sequence_number,
        CASE
            WHEN sequence_number <= 30
                THEN timestamp '2012-01-10' + ((sequence_number - 1) * interval '10 days')
            ELSE timestamp '2013-01-10' + ((sequence_number - 31) * interval '10 days')
        END AS orderdate,
        1 + mod(sequence_number - 1, 3) AS territoryid
    FROM generate_series(1, 60) AS sequence_number
)
INSERT INTO sales.salesorderheader (
    salesorderid,
    revisionnumber,
    orderdate,
    duedate,
    shipdate,
    status,
    onlineorderflag,
    salesordernumber,
    purchaseordernumber,
    accountnumber,
    customerid,
    salespersonid,
    territoryid,
    subtotal,
    taxamt,
    freight,
    totaldue,
    modifieddate
)
SELECT
    50000 + sequence_number,
    1,
    orderdate,
    orderdate + interval '7 days',
    orderdate + interval '3 days',
    5,
    mod(sequence_number, 2) = 0,
    'SO' || lpad((50000 + sequence_number)::text, 5, '0'),
    CASE
        WHEN mod(sequence_number, 2) = 0
            THEN 'PO' || lpad(sequence_number::text, 5, '0')
    END,
    '10-4020-' || lpad(territoryid::text, 4, '0'),
    territoryid,
    CASE territoryid
        WHEN 1 THEN 3
        WHEN 2 THEN 4
        ELSE 7
    END,
    territoryid,
    0,
    0,
    0,
    0,
    orderdate
FROM generated_orders;

WITH order_lines AS (
    SELECT
        header.salesorderid,
        header.orderdate,
        product_line.line_offset,
        product.productid,
        product.listprice
    FROM sales.salesorderheader AS header
    CROSS JOIN generate_series(0, 2) AS product_line(line_offset)
    JOIN production.product AS product
        ON product.productid = 1001 + product_line.line_offset
)
INSERT INTO sales.salesorderdetail (
    salesorderdetailid,
    salesorderid,
    carriertrackingnumber,
    orderqty,
    productid,
    unitprice,
    unitpricediscount,
    modifieddate
)
SELECT
    ((salesorderid - 50001) * 3) + line_offset + 1,
    salesorderid,
    'TRACK-' || lpad(salesorderid::text, 5, '0'),
    CASE
        WHEN extract(year FROM orderdate) = 2012
            THEN 1 + mod(salesorderid, 3)::smallint
        ELSE 3 + mod(salesorderid, 3)::smallint
    END,
    productid,
    listprice,
    CASE
        WHEN mod(salesorderid + line_offset, 7) = 0 THEN 0.0500
        ELSE 0.0000
    END,
    orderdate
FROM order_lines;

WITH order_totals AS (
    SELECT
        salesorderid,
        round(
            sum(orderqty * unitprice * (1 - unitpricediscount))::numeric,
            4
        ) AS subtotal
    FROM sales.salesorderdetail
    GROUP BY salesorderid
)
UPDATE sales.salesorderheader AS header
SET
    subtotal = totals.subtotal,
    taxamt = round(totals.subtotal * 0.0825, 4),
    freight = round(8 + (header.territoryid * 1.25), 4),
    totaldue = round(
        totals.subtotal + (totals.subtotal * 0.0825) + 8 + (header.territoryid * 1.25),
        4
    )
FROM order_totals AS totals
WHERE header.salesorderid = totals.salesorderid;

WITH territory_totals AS (
    SELECT
        territoryid,
        sum(CASE WHEN extract(year FROM orderdate) = 2012 THEN totaldue ELSE 0 END) AS saleslastyear,
        sum(CASE WHEN extract(year FROM orderdate) = 2013 THEN totaldue ELSE 0 END) AS salesytd
    FROM sales.salesorderheader
    GROUP BY territoryid
)
UPDATE sales.salesterritory AS territory
SET
    saleslastyear = totals.saleslastyear,
    salesytd = totals.salesytd
FROM territory_totals AS totals
WHERE territory.territoryid = totals.territoryid;

WITH salesperson_totals AS (
    SELECT
        salespersonid,
        sum(CASE WHEN extract(year FROM orderdate) = 2012 THEN totaldue ELSE 0 END) AS saleslastyear,
        sum(CASE WHEN extract(year FROM orderdate) = 2013 THEN totaldue ELSE 0 END) AS salesytd
    FROM sales.salesorderheader
    WHERE salespersonid IS NOT NULL
    GROUP BY salespersonid
)
UPDATE sales.salesperson AS salesperson
SET
    saleslastyear = totals.saleslastyear,
    salesytd = totals.salesytd
FROM salesperson_totals AS totals
WHERE salesperson.businessentityid = totals.salespersonid;
