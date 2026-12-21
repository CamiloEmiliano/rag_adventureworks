\set ON_ERROR_STOP on

DROP SCHEMA IF EXISTS sales CASCADE;
DROP SCHEMA IF EXISTS production CASCADE;
DROP SCHEMA IF EXISTS humanresources CASCADE;
DROP SCHEMA IF EXISTS person CASCADE;

CREATE SCHEMA person;
CREATE SCHEMA humanresources;
CREATE SCHEMA production;
CREATE SCHEMA sales;

CREATE TABLE person.person (
    businessentityid integer PRIMARY KEY,
    persontype character(2) NOT NULL,
    namestyle boolean NOT NULL DEFAULT false,
    title character varying(8),
    firstname character varying(50) NOT NULL,
    middlename character varying(50),
    lastname character varying(50) NOT NULL,
    suffix character varying(10),
    emailpromotion integer NOT NULL DEFAULT 0,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE humanresources.department (
    departmentid smallint PRIMARY KEY,
    name character varying(50) NOT NULL UNIQUE,
    groupname character varying(50) NOT NULL,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE humanresources.employee (
    businessentityid integer PRIMARY KEY
        REFERENCES person.person (businessentityid),
    nationalidnumber character varying(15) NOT NULL UNIQUE,
    loginid character varying(256) NOT NULL UNIQUE,
    jobtitle character varying(100) NOT NULL,
    birthdate date NOT NULL,
    maritalstatus character(1) NOT NULL,
    gender character(1) NOT NULL,
    hiredate date NOT NULL,
    salariedflag boolean NOT NULL DEFAULT true,
    vacationhours smallint NOT NULL DEFAULT 0,
    sickleavehours smallint NOT NULL DEFAULT 0,
    currentflag boolean NOT NULL DEFAULT true,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE humanresources.employeedepartmenthistory (
    businessentityid integer NOT NULL
        REFERENCES humanresources.employee (businessentityid),
    departmentid smallint NOT NULL
        REFERENCES humanresources.department (departmentid),
    startdate date NOT NULL,
    enddate date,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (businessentityid, departmentid, startdate),
    CHECK (enddate IS NULL OR enddate >= startdate)
);

CREATE TABLE production.location (
    locationid smallint PRIMARY KEY,
    name character varying(50) NOT NULL UNIQUE,
    costrate numeric(12, 4) NOT NULL DEFAULT 0,
    availability numeric(8, 2) NOT NULL DEFAULT 0,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE production.product (
    productid integer PRIMARY KEY,
    name character varying(50) NOT NULL UNIQUE,
    productnumber character varying(25) NOT NULL UNIQUE,
    makeflag boolean NOT NULL DEFAULT true,
    finishedgoodsflag boolean NOT NULL DEFAULT true,
    color character varying(15),
    standardcost numeric(19, 4) NOT NULL,
    listprice numeric(19, 4) NOT NULL,
    productline character(2),
    class character(2),
    style character(2),
    sellstartdate date NOT NULL,
    sellenddate date,
    discontinueddate date,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (standardcost >= 0),
    CHECK (listprice >= 0)
);

CREATE TABLE production.productinventory (
    productid integer NOT NULL
        REFERENCES production.product (productid),
    locationid smallint NOT NULL
        REFERENCES production.location (locationid),
    shelf character varying(10) NOT NULL,
    bin smallint NOT NULL,
    quantity smallint NOT NULL DEFAULT 0,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (productid, locationid),
    CHECK (bin >= 0),
    CHECK (quantity >= 0)
);

CREATE TABLE sales.salesterritory (
    territoryid integer PRIMARY KEY,
    name character varying(50) NOT NULL UNIQUE,
    countryregioncode character varying(3) NOT NULL,
    "group" character varying(50) NOT NULL,
    salesytd numeric(19, 4) NOT NULL DEFAULT 0,
    saleslastyear numeric(19, 4) NOT NULL DEFAULT 0,
    costytd numeric(19, 4) NOT NULL DEFAULT 0,
    costlastyear numeric(19, 4) NOT NULL DEFAULT 0,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sales.customer (
    customerid integer PRIMARY KEY,
    personid integer UNIQUE
        REFERENCES person.person (businessentityid),
    storeid integer,
    territoryid integer NOT NULL
        REFERENCES sales.salesterritory (territoryid),
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK ((personid IS NOT NULL) <> (storeid IS NOT NULL))
);

CREATE TABLE sales.salesperson (
    businessentityid integer PRIMARY KEY
        REFERENCES humanresources.employee (businessentityid),
    territoryid integer
        REFERENCES sales.salesterritory (territoryid),
    salesquota numeric(19, 4),
    bonus numeric(19, 4) NOT NULL DEFAULT 0,
    commissionpct numeric(9, 4) NOT NULL DEFAULT 0,
    salesytd numeric(19, 4) NOT NULL DEFAULT 0,
    saleslastyear numeric(19, 4) NOT NULL DEFAULT 0,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sales.salesorderheader (
    salesorderid integer PRIMARY KEY,
    revisionnumber smallint NOT NULL DEFAULT 1,
    orderdate timestamp without time zone NOT NULL,
    duedate timestamp without time zone NOT NULL,
    shipdate timestamp without time zone,
    status smallint NOT NULL DEFAULT 5,
    onlineorderflag boolean NOT NULL DEFAULT false,
    salesordernumber character varying(25) NOT NULL UNIQUE,
    purchaseordernumber character varying(25),
    accountnumber character varying(15),
    customerid integer NOT NULL
        REFERENCES sales.customer (customerid),
    salespersonid integer
        REFERENCES sales.salesperson (businessentityid),
    territoryid integer NOT NULL
        REFERENCES sales.salesterritory (territoryid),
    subtotal numeric(19, 4) NOT NULL DEFAULT 0,
    taxamt numeric(19, 4) NOT NULL DEFAULT 0,
    freight numeric(19, 4) NOT NULL DEFAULT 0,
    totaldue numeric(19, 4) NOT NULL DEFAULT 0,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (duedate >= orderdate),
    CHECK (shipdate IS NULL OR shipdate >= orderdate)
);

CREATE TABLE sales.salesorderdetail (
    salesorderdetailid integer PRIMARY KEY,
    salesorderid integer NOT NULL
        REFERENCES sales.salesorderheader (salesorderid),
    carriertrackingnumber character varying(25),
    orderqty smallint NOT NULL,
    productid integer NOT NULL
        REFERENCES production.product (productid),
    unitprice numeric(19, 4) NOT NULL,
    unitpricediscount numeric(9, 4) NOT NULL DEFAULT 0,
    modifieddate timestamp without time zone NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (orderqty > 0),
    CHECK (unitprice >= 0),
    CHECK (unitpricediscount >= 0 AND unitpricediscount <= 1)
);

CREATE INDEX employee_hiredate_idx
    ON humanresources.employee (hiredate);
CREATE INDEX productinventory_quantity_idx
    ON production.productinventory (quantity);
CREATE INDEX salesorderheader_orderdate_idx
    ON sales.salesorderheader (orderdate);
CREATE INDEX salesorderheader_territory_idx
    ON sales.salesorderheader (territoryid, orderdate);
CREATE INDEX salesorderdetail_product_idx
    ON sales.salesorderdetail (productid, salesorderid);

COMMENT ON TABLE person.person IS
    'Business entities representing people, including employees and individual customers.';
COMMENT ON TABLE humanresources.employee IS
    'Employment records joined to person.person through businessentityid.';
COMMENT ON TABLE sales.salesorderheader IS
    'Order-level transaction dates, customers, salespeople, and territories.';
COMMENT ON TABLE sales.salesorderdetail IS
    'Item-level order quantities, prices, discounts, and products.';
COMMENT ON TABLE production.productinventory IS
    'Physical inventory quantities by product and storage location.';
